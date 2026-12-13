"""Typer CLI entrypoint for fin-extract."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import urllib.request
from pathlib import Path
from typing import Literal, Optional

import typer
import uvicorn
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from fin_extract.evals.dataset import EvalCase, load_dataset
from fin_extract.evals.reporter import (
    load_run_result,
    print_leaderboard,
    print_run_comparison,
)
from fin_extract.evals.runner import load_benchmark_config, run_benchmark
from fin_extract.ingestion.router import ingest_document
from fin_extract.llm.agent import extract_document
from fin_extract.llm.client import ResponseCache
from fin_extract.llm.prompts import load_prompt
from fin_extract.schemas.registry import list_schemas
from fin_extract.web.app import create_app

load_dotenv()

app = typer.Typer(
    name="fin-extract",
    help="Extract structured financial data (CSV/XLSX/PDF) and benchmark models & prompts.",
    no_args_is_help=True,
)
console = Console()


@app.command("schemas")
def cmd_schemas() -> None:
    """List available financial extraction schemas."""
    for name in list_schemas():
        console.print(f"- [cyan]{name}[/cyan]")


@app.command("free-models")
def cmd_free_models(
    tools_only: bool = typer.Option(
        False, "--tools-only", help="Show only free models that support tool calling"
    ),
    limit: int = typer.Option(25, "--limit", "-n", help="Max models to display"),
) -> None:
    """List currently available :free models on OpenRouter (no API key needed)."""
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/models",
        headers={"User-Agent": "fin-extract/0.1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    models = [
        m for m in payload.get("data", []) if str(m.get("id", "")).endswith(":free")
    ]
    if tools_only:
        models = [
            m for m in models if "tools" in (m.get("supported_parameters") or [])
        ]

    table = Table(title=f"OpenRouter :free Models ({len(models)} found)")
    table.add_column("Model ID (for fin-extract)", style="cyan")
    table.add_column("Context", justify="right")
    table.add_column("Tools", justify="center")
    for m in models[:limit]:
        has_tools = "tools" in (m.get("supported_parameters") or [])
        table.add_row(
            f"openrouter/{m['id']}",
            str(m.get("context_length") or "—"),
            "✓" if has_tools else "—",
        )
    console.print(table)


@app.command("extract")
def cmd_extract(
    file: Path = typer.Argument(..., exists=True, help="Path to CSV, XLSX, or PDF file"),
    schema: str = typer.Option(..., "--schema", "-s", help="Schema: pnl, balance_sheet, or bank_statement"),
    model: str = typer.Option("gemini/gemini-2.5-flash", "--model", "-m", help="Model ID (e.g. gemini/gemini-2.5-flash, groq/..., openai/..., ollama/...)"),
    prompt: str = typer.Option("v2_accounting_rules", "--prompt", "-p", help="Prompt ID or YAML path"),
    mode: Literal["single_shot", "tool_assisted"] = typer.Option(
        "tool_assisted", "--mode", help="Extraction mode: single_shot or tool_assisted"
    ),
    pdf_mode: Literal["text", "vision"] = typer.Option(
        "text", "--pdf-mode", help="PDF ingestion mode: text or vision"
    ),
    prompts_dir: Path = typer.Option(Path("prompts"), "--prompts-dir", help="Prompts directory"),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Runs directory for UI history"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass local response cache"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write full JSON result to file"),
) -> None:
    """Extract structured financial data from a single document."""
    doc = ingest_document(file, pdf_mode=pdf_mode)
    prompt_tpl = load_prompt(prompt, prompts_dir=prompts_dir)
    cache = ResponseCache(runs_dir / ".cache")

    result = asyncio.run(
        extract_document(
            document=doc,
            schema_name=schema,
            model=model,
            prompt=prompt_tpl,
            mode=mode,
            cache=cache,
            use_cache=not no_cache,
        )
    )

    # Persist to runs/extractions/ so single extractions show up in `fin-extract ui`
    ext_dir = runs_dir / "extractions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{file.stem}"
    ext_path = ext_dir / f"{ext_id}.json"
    ext_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Saved extraction result to {output}[/green]")
    else:
        console.print_json(json.dumps(result.parsed_data or {"error": result.validation_error}, indent=2))

    passed_inv = sum(1 for c in result.invariants if c.passed)
    console.print(
        f"\n[dim]Valid: {result.schema_valid} | Invariants: {passed_inv}/{len(result.invariants)} | "
        f"Turns: {result.turns} | Tools: {len(result.tool_calls)} | "
        f"Latency: {result.latency_ms:.0f}ms | Cost: ${result.cost_usd:.4f} | Cached: {result.cached} | "
        f"Saved for UI: {ext_path}[/dim]"
    )


@app.command("eval")
def cmd_eval(
    config: Path = typer.Argument(Path("configs/benchmark.yaml"), exists=True, help="Benchmark YAML config"),
    case: Optional[str] = typer.Option(
        None, "--case", "-c", help="Run only a single case ID from the dataset manifest"
    ),
    file: Optional[Path] = typer.Option(
        None, "--file", "-f", exists=True, help="Benchmark a single ad-hoc file (CSV/XLSX/PDF) without expected JSON"
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", "-s", help="Schema for --file (pnl, balance_sheet, or bank_statement)"
    ),
) -> None:
    """Run a multi-model, multi-prompt benchmark matrix and generate reports."""
    cfg = load_benchmark_config(config)
    cases_override: list[EvalCase] | None = None

    if file is not None:
        if not schema:
            raise typer.BadParameter("--schema is required when using --file")
        cases_override = [
            EvalCase(
                id=file.stem,
                name=f"{file.name} (unlabeled)",
                schema_name=schema,
                document_path=str(file.resolve()),
                expected_path="",
                expected_data={},
            )
        ]
    elif case is not None:
        all_cases = load_dataset(cfg.dataset_manifest)
        matched = [c for c in all_cases if c.id == case]
        if not matched:
            valid = ", ".join(c.id for c in all_cases)
            raise typer.BadParameter(f"Case {case!r} not found. Available: {valid}")
        cases_override = matched

    console.print(
        f"[bold]Running benchmark:[/bold] {cfg.name}\n"
        f"Models: {', '.join(cfg.models)}\n"
        f"Prompts: {', '.join(cfg.prompts)} | Modes: {', '.join(cfg.modes)}"
    )
    run_result, run_dir = asyncio.run(run_benchmark(cfg, cases_override=cases_override))
    print_leaderboard(run_result, console=console)
    if run_dir:
        console.print(f"\n[green]Saved JSON:[/green] {run_dir / 'results.json'}")
        console.print(f"[green]Saved HTML:[/green] {run_dir / 'report.html'}")


@app.command("compare")
def cmd_compare(
    run_a: Path = typer.Argument(..., exists=True, help="Baseline run directory or results.json"),
    run_b: Path = typer.Argument(..., exists=True, help="Candidate run directory or results.json"),
) -> None:
    """Compare two historical benchmark runs side-by-side."""
    ra = load_run_result(run_a)
    rb = load_run_result(run_b)
    print_run_comparison(ra, rb, console=console)


@app.command("ui")
def cmd_ui(
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Directory containing eval runs"),
    eval_dir: Path = typer.Option(Path("data/eval_set"), "--eval-dir", help="Eval dataset directory for saving HITL ground truth"),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
) -> None:
    """Launch the local FastAPI Web UI viewer for browsing eval runs and diffs."""
    console.print(f"[bold green]Starting fin-extract Web UI[/bold green] at http://{host}:{port}")
    web_app = create_app(runs_dir=runs_dir, eval_dir=eval_dir)
    uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
