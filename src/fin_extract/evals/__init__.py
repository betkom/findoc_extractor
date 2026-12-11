"""Evaluation dataset, metrics, benchmark runner, and reporting."""

from fin_extract.evals.dataset import EvalCase, load_dataset
from fin_extract.evals.metrics import CaseScore, FieldDiff, ListMetric, score_extraction
from fin_extract.evals.reporter import (
    generate_html_report,
    load_run_result,
    print_leaderboard,
    print_run_comparison,
)
from fin_extract.evals.runner import (
    BenchmarkConfig,
    ComboSummary,
    EvalRecord,
    EvalRunResult,
    load_benchmark_config,
    run_benchmark,
)

__all__ = [
    "BenchmarkConfig",
    "CaseScore",
    "ComboSummary",
    "EvalCase",
    "EvalRecord",
    "EvalRunResult",
    "FieldDiff",
    "ListMetric",
    "generate_html_report",
    "load_benchmark_config",
    "load_dataset",
    "load_run_result",
    "print_leaderboard",
    "print_run_comparison",
    "run_benchmark",
    "score_extraction",
]
