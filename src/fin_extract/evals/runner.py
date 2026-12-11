"""Async benchmark matrix runner (models × prompts × extraction modes × pdf modes)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from fin_extract.evals.dataset import EvalCase, load_dataset
from fin_extract.evals.metrics import CaseScore, score_extraction
from fin_extract.ingestion.router import ingest_document
from fin_extract.llm.agent import extract_document
from fin_extract.llm.client import ExtractionResult, LLMClient, ResponseCache
from fin_extract.llm.prompts import load_prompt


class BenchmarkConfig(BaseModel):
    """Configuration for a multi-model, multi-prompt eval matrix."""

    name: str = "financial-extraction-benchmark"
    dataset_manifest: str = "data/eval_set/manifest.json"
    prompts_dir: str = "prompts"
    runs_dir: str = "runs"
    models: list[str]
    prompts: list[str]
    modes: list[Literal["single_shot", "tool_assisted"]] = Field(
        default_factory=lambda: ["single_shot"]
    )
    pdf_modes: list[Literal["text", "vision"]] = Field(default_factory=lambda: ["text"])
    concurrency: int = 4
    use_cache: bool = True
    max_turns: int = 5


class EvalRecord(BaseModel):
    """Single evaluated cell in the benchmark matrix."""

    case_id: str
    case_name: str
    schema_name: str
    document_path: str
    pdf_mode: str = "text"
    expected_data: dict
    extraction: ExtractionResult
    score: CaseScore


class ComboSummary(BaseModel):
    """Aggregated metrics for one (model, prompt_id, mode, pdf_mode) combination."""

    model: str
    prompt_id: str
    mode: str
    pdf_mode: str
    cases_count: int
    overall_score: float
    schema_valid_rate: float
    scalar_accuracy: float
    list_f1: float
    invariant_pass_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    avg_tool_calls: float


class EvalRunResult(BaseModel):
    """Complete persisted result of a benchmark run."""

    run_id: str
    name: str
    created_at: str
    config: BenchmarkConfig
    leaderboard: list[ComboSummary] = Field(default_factory=list)
    records: list[EvalRecord] = Field(default_factory=list)


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return BenchmarkConfig.model_validate(data)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _aggregate_leaderboard(records: list[EvalRecord]) -> list[ComboSummary]:
    groups: dict[tuple[str, str, str, str], list[EvalRecord]] = {}
    for rec in records:
        key = (
            rec.extraction.model,
            rec.extraction.prompt_id,
            rec.extraction.mode,
            rec.pdf_mode,
        )
        groups.setdefault(key, []).append(rec)

    summaries: list[ComboSummary] = []
    for (model, prompt_id, mode, pdf_mode), recs in groups.items():
        n = len(recs)
        latencies = [r.extraction.latency_ms for r in recs]
        summaries.append(
            ComboSummary(
                model=model,
                prompt_id=prompt_id,
                mode=mode,
                pdf_mode=pdf_mode,
                cases_count=n,
                overall_score=round(sum(r.score.overall_score for r in recs) / n, 4),
                schema_valid_rate=round(
                    sum(1 for r in recs if r.score.schema_valid) / n, 4
                ),
                scalar_accuracy=round(sum(r.score.scalar_accuracy for r in recs) / n, 4),
                list_f1=round(sum(r.score.list_f1 for r in recs) / n, 4),
                invariant_pass_rate=round(
                    sum(r.score.invariant_pass_rate for r in recs) / n, 4
                ),
                avg_latency_ms=round(sum(latencies) / n, 2),
                p95_latency_ms=_percentile(latencies, 95),
                total_cost_usd=round(sum(r.extraction.cost_usd for r in recs), 6),
                avg_tool_calls=round(
                    sum(len(r.extraction.tool_calls) for r in recs) / n, 2
                ),
            )
        )

    summaries.sort(key=lambda s: (-s.overall_score, s.total_cost_usd, s.avg_latency_ms))
    return summaries


async def run_benchmark(
    config: BenchmarkConfig,
    client: LLMClient | None = None,
    save_outputs: bool = True,
    cases_override: list[EvalCase] | None = None,
) -> tuple[EvalRunResult, Path | None]:
    """Execute the full benchmark matrix and optionally persist JSON + HTML outputs."""
    cases = cases_override if cases_override is not None else load_dataset(config.dataset_manifest)
    if not cases:
        raise ValueError("No evaluation cases to run.")
    prompts = [load_prompt(p, prompts_dir=config.prompts_dir) for p in config.prompts]
    cache = ResponseCache(Path(config.runs_dir) / ".cache")
    llm = client or LLMClient()
    sem = asyncio.Semaphore(max(1, config.concurrency))

    async def _run_one(
        case: EvalCase,
        model: str,
        prompt_tpl,
        mode: Literal["single_shot", "tool_assisted"],
        pdf_mode: Literal["text", "vision"],
    ) -> EvalRecord:
        async with sem:
            ingested = ingest_document(case.document_path, pdf_mode=pdf_mode)
            try:
                extraction = await extract_document(
                    document=ingested,
                    schema_name=case.schema_name,
                    model=model,
                    prompt=prompt_tpl,
                    mode=mode,
                    client=llm,
                    cache=cache,
                    use_cache=config.use_cache,
                    max_turns=config.max_turns,
                )
            except Exception as exc:
                extraction = ExtractionResult(
                    model=model,
                    prompt_id=prompt_tpl.id,
                    prompt_hash=prompt_tpl.content_hash,
                    mode=mode,
                    schema_name=case.schema_name,
                    source_path=case.document_path,
                    pdf_mode=ingested.pdf_mode,
                    schema_valid=False,
                    validation_error=f"Runtime error: {type(exc).__name__}: {exc}",
                )

            score = score_extraction(
                case_id=case.id,
                schema_name=case.schema_name,
                expected=case.expected_data,
                predicted=extraction.parsed_data,
                schema_valid=extraction.schema_valid,
                invariants=extraction.invariants,
            )
            return EvalRecord(
                case_id=case.id,
                case_name=case.name,
                schema_name=case.schema_name,
                document_path=case.document_path,
                pdf_mode=pdf_mode,
                expected_data=case.expected_data,
                extraction=extraction,
                score=score,
            )

    tasks = []
    for model in config.models:
        for prompt_tpl in prompts:
            for mode in config.modes:
                for pdf_mode in config.pdf_modes:
                    for case in cases:
                        tasks.append(_run_one(case, model, prompt_tpl, mode, pdf_mode))

    records = await asyncio.gather(*tasks)
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%d_%H%M%S")
    run_result = EvalRunResult(
        run_id=run_id,
        name=config.name,
        created_at=now.isoformat(),
        config=config,
        leaderboard=_aggregate_leaderboard(list(records)),
        records=list(records),
    )

    run_dir: Path | None = None
    if save_outputs:
        from fin_extract.evals.reporter import generate_html_report

        run_dir = Path(config.runs_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text(
            run_result.model_dump_json(indent=2), encoding="utf-8"
        )
        generate_html_report(run_result, run_dir / "report.html")

    return run_result, run_dir
