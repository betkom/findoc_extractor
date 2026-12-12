"""Rich CLI tables, run comparison, and self-contained HTML report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from fin_extract.evals.runner import EvalRunResult


def load_run_result(run_path: str | Path) -> EvalRunResult:
    p = Path(run_path)
    if p.is_dir():
        p = p / "results.json"
    return EvalRunResult.model_validate_json(p.read_text(encoding="utf-8"))


def print_leaderboard(run: EvalRunResult, console: Console | None = None) -> None:
    out = console or Console()
    table = Table(title=f"Benchmark Leaderboard — {run.name} ({run.run_id})")
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Prompt", style="magenta")
    table.add_column("Mode", style="blue")
    table.add_column("PDF", style="dim")
    table.add_column("Overall", justify="right", style="bold green")
    table.add_column("Valid", justify="right")
    table.add_column("Scalar", justify="right")
    table.add_column("List F1", justify="right")
    table.add_column("Invariants", justify="right")
    table.add_column("Tools", justify="right")
    table.add_column("Avg ms", justify="right")
    table.add_column("Cost ($)", justify="right", style="yellow")

    for row in run.leaderboard:
        table.add_row(
            row.model,
            row.prompt_id,
            row.mode,
            row.pdf_mode,
            f"{row.overall_score * 100:.1f}%",
            f"{row.schema_valid_rate * 100:.0f}%",
            f"{row.scalar_accuracy * 100:.1f}%",
            f"{row.list_f1 * 100:.1f}%",
            f"{row.invariant_pass_rate * 100:.1f}%",
            f"{row.avg_tool_calls:.1f}",
            f"{row.avg_latency_ms:.0f}",
            f"${row.total_cost_usd:.4f}",
        )
    out.print(table)


def print_run_comparison(
    run_a: EvalRunResult, run_b: EvalRunResult, console: Console | None = None
) -> None:
    out = console or Console()
    map_a = {(r.model, r.prompt_id, r.mode, r.pdf_mode): r for r in run_a.leaderboard}
    map_b = {(r.model, r.prompt_id, r.mode, r.pdf_mode): r for r in run_b.leaderboard}
    all_keys = sorted(set(map_a.keys()) | set(map_b.keys()))

    table = Table(title=f"Run Comparison: {run_a.run_id} → {run_b.run_id}")
    table.add_column("Model / Prompt / Mode")
    table.add_column("Score A", justify="right")
    table.add_column("Score B", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Latency Δ (ms)", justify="right")
    table.add_column("Cost Δ ($)", justify="right")

    for key in all_keys:
        a = map_a.get(key)
        b = map_b.get(key)
        label = f"{key[0]} | {key[1]} | {key[2]}"
        sa = f"{a.overall_score * 100:.1f}%" if a else "—"
        sb = f"{b.overall_score * 100:.1f}%" if b else "—"
        if a and b:
            d_score = (b.overall_score - a.overall_score) * 100
            d_lat = b.avg_latency_ms - a.avg_latency_ms
            d_cost = b.total_cost_usd - a.total_cost_usd
            color = "green" if d_score >= 0 else "red"
            delta_str = f"[{color}]{d_score:+.1f}%[/{color}]"
            lat_str = f"{d_lat:+.0f}"
            cost_str = f"{d_cost:+.4f}"
        else:
            delta_str = lat_str = cost_str = "—"
        table.add_row(label, sa, sb, delta_str, lat_str, cost_str)

    out.print(table)


def generate_html_report(run: EvalRunResult, output_path: str | Path) -> Path:
    """Generate a self-contained offline HTML report with leaderboard, diffs, and tool traces."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    best = run.leaderboard[0] if run.leaderboard else None
    total_cost = sum(r.total_cost_usd for r in run.leaderboard)
    avg_lat = (
        sum(r.avg_latency_ms for r in run.leaderboard) / len(run.leaderboard)
        if run.leaderboard
        else 0.0
    )

    leaderboard_rows = []
    for row in run.leaderboard:
        pct = round(row.overall_score * 100, 1)
        leaderboard_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(row.model)}</strong></td>
              <td><span class="pill">{html.escape(row.prompt_id)}</span></td>
              <td><span class="pill mode-{html.escape(row.mode)}">{html.escape(row.mode)}</span></td>
              <td>{html.escape(row.pdf_mode)}</td>
              <td>
                <div class="bar-wrap"><div class="bar" style="width:{pct}%"></div><span>{pct}%</span></div>
              </td>
              <td>{row.schema_valid_rate * 100:.0f}%</td>
              <td>{row.scalar_accuracy * 100:.1f}%</td>
              <td>{row.list_f1 * 100:.1f}%</td>
              <td>{row.invariant_pass_rate * 100:.1f}%</td>
              <td>{row.avg_tool_calls:.1f}</td>
              <td>{row.avg_latency_ms:.0f} ms</td>
              <td>${row.total_cost_usd:.4f}</td>
            </tr>
            """
        )

    record_cards = []
    for idx, rec in enumerate(run.records):
        status_cls = "ok" if rec.score.overall_score >= 0.9 else ("warn" if rec.score.overall_score >= 0.6 else "bad")
        diff_rows = []
        for d in rec.score.field_diffs:
            cls = "match" if d.matched else "mismatch"
            diff_rows.append(
                f"<tr class='{cls}'><td>{html.escape(d.field)}</td>"
                f"<td><code>{html.escape(str(d.expected))}</code></td>"
                f"<td><code>{html.escape(str(d.actual))}</code></td>"
                f"<td>{html.escape(d.reason)}</td></tr>"
            )
        list_rows = []
        for lm in rec.score.list_metrics:
            list_rows.append(
                f"<tr><td>{html.escape(lm.field)}</td><td>{lm.matched_count}/{lm.expected_count} (pred {lm.predicted_count})</td>"
                f"<td>{lm.precision * 100:.1f}%</td><td>{lm.recall * 100:.1f}%</td><td><strong>{lm.f1 * 100:.1f}%</strong></td></tr>"
            )
        inv_badges = "".join(
            f"<span class='badge {'pass' if c.passed else 'fail'}' title='{html.escape(c.message)}'>"
            f"{'✓' if c.passed else '✗'} {html.escape(c.name)}</span>"
            for c in rec.score.invariants
        )
        parsed_json = html.escape(
            json.dumps(rec.extraction.parsed_data, indent=2)
        ) if rec.extraction.parsed_data else ""
        trace_json = html.escape(
            json.dumps([t.model_dump() for t in rec.extraction.tool_calls], indent=2)
        )
        err_html = (
            f"<div class='error-box'>{html.escape(rec.extraction.validation_error)}</div>"
            if rec.extraction.validation_error
            else ""
        )

        record_cards.append(
            f"""
            <details class="card {status_cls}">
              <summary>
                <span class="score-chip {status_cls}">{rec.score.overall_score * 100:.1f}%</span>
                <strong>{html.escape(rec.case_name)}</strong>
                <span class="meta">{html.escape(rec.schema_name)} · {html.escape(rec.extraction.model)} · {html.escape(rec.extraction.prompt_id)} · {html.escape(rec.extraction.mode)} · {rec.extraction.latency_ms:.0f}ms · {len(rec.extraction.tool_calls)} tool calls</span>
              </summary>
              <div class="card-body">
                {err_html}
                <div class="invariants">{inv_badges or '<span class="meta">No invariants evaluated</span>'}</div>
                <h4>Scalar Field Diffs</h4>
                <table class="mini">
                  <thead><tr><th>Field</th><th>Expected</th><th>Predicted</th><th>Status</th></tr></thead>
                  <tbody>{''.join(diff_rows)}</tbody>
                </table>
                <h4>Line-Item / Transaction Metrics</h4>
                <table class="mini">
                  <thead><tr><th>List Field</th><th>Matched</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
                  <tbody>{''.join(list_rows) or '<tr><td colspan="5">No list fields</td></tr>'}</tbody>
                </table>
                {f'<details class="trace"><summary>Extracted JSON</summary><pre>{parsed_json}</pre></details>' if parsed_json else ''}
                {f'<details class="trace"><summary>Tool-Call Trace ({len(rec.extraction.tool_calls)} calls)</summary><pre>{trace_json}</pre></details>' if rec.extraction.tool_calls else ''}
              </div>
            </details>
            """
        )

    best_label = (
        f"{best.model} ({best.prompt_id} / {best.mode}) — {best.overall_score * 100:.1f}%"
        if best
        else "N/A"
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>fin-extract Report — {html.escape(run.run_id)}</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a23; --border:#262b38; --text:#e6e8ef; --muted:#9aa3b2; --accent:#5b8cff; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; padding:28px; }}
  .container {{ max-width:1280px; margin:0 auto; }}
  h1 {{ margin:0 0 4px; font-size:1.6rem; }}
  h2 {{ margin:28px 0 12px; font-size:1.15rem; }}
  h4 {{ margin:14px 0 6px; font-size:0.9rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .sub {{ color:var(--muted); font-size:0.9rem; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .label {{ font-size:0.78rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.15rem; font-weight:600; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:0.88rem; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#1d2130; color:var(--muted); font-weight:600; }}
  .bar-wrap {{ display:flex; align-items:center; gap:8px; min-width:110px; }}
  .bar {{ height:8px; background:var(--accent); border-radius:4px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; background:#23283a; font-size:0.78rem; }}
  .pill.mode-tool_assisted {{ background:#1f3354; color:#8bb8ff; }}
  details.card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:10px; }}
  details.card summary {{ padding:12px 16px; cursor:pointer; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
  .card-body {{ padding:0 16px 16px; border-top:1px solid var(--border); }}
  .score-chip {{ font-weight:700; font-size:0.82rem; padding:2px 8px; border-radius:6px; }}
  .score-chip.ok {{ background:rgba(34,197,94,0.18); color:var(--ok); }}
  .score-chip.warn {{ background:rgba(245,158,11,0.18); color:var(--warn); }}
  .score-chip.bad {{ background:rgba(239,68,68,0.18); color:var(--bad); }}
  .meta {{ color:var(--muted); font-size:0.82rem; }}
  .invariants {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:12px; }}
  .badge {{ font-size:0.76rem; padding:3px 8px; border-radius:6px; }}
  .badge.pass {{ background:rgba(34,197,94,0.15); color:var(--ok); }}
  .badge.fail {{ background:rgba(239,68,68,0.18); color:var(--bad); }}
  table.mini {{ margin-top:6px; font-size:0.82rem; }}
  tr.mismatch td {{ background:rgba(239,68,68,0.08); }}
  .error-box {{ margin-top:12px; padding:10px; border-radius:6px; background:rgba(239,68,68,0.15); color:#fca5a5; font-family:monospace; font-size:0.82rem; }}
  details.trace {{ margin-top:12px; }}
  pre {{ background:#0b0d12; padding:12px; border-radius:8px; overflow:auto; font-size:0.78rem; color:#cbd5e1; }}
</style>
</head>
<body>
<div class="container">
  <h1>fin-extract Benchmark Report</h1>
  <div class="sub">{html.escape(run.name)} · Run ID: <code>{html.escape(run.run_id)}</code> · {html.escape(run.created_at)}</div>

  <div class="kpis">
    <div class="kpi"><div class="label">Top Configuration</div><div class="val">{html.escape(best_label)}</div></div>
    <div class="kpi"><div class="label">Evaluated Cells</div><div class="val">{len(run.records)}</div></div>
    <div class="kpi"><div class="label">Total API Cost</div><div class="val">${total_cost:.4f}</div></div>
    <div class="kpi"><div class="label">Mean Latency</div><div class="val">{avg_lat:.0f} ms</div></div>
  </div>

  <h2>Model × Prompt Leaderboard</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Prompt</th><th>Mode</th><th>PDF</th><th>Overall</th>
        <th>Valid</th><th>Scalar</th><th>List F1</th><th>Invariants</th>
        <th>Avg Tools</th><th>Avg Latency</th><th>Total Cost</th>
      </tr>
    </thead>
    <tbody>
      {''.join(leaderboard_rows)}
    </tbody>
  </table>

  <h2>Per-Document Inspection &amp; Field Diffs</h2>
  {''.join(record_cards)}
</div>
</body>
</html>
"""
    out_file.write_text(page, encoding="utf-8")
    return out_file
