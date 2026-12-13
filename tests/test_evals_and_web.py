"""Tests for eval metrics, benchmark runner, HTML report, and FastAPI Web UI."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fin_extract.evals.metrics import score_extraction
from fin_extract.evals.runner import BenchmarkConfig, run_benchmark
from fin_extract.schemas.registry import get_schema
from fin_extract.web.app import create_app

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / "data" / "eval_set" / "expected"


def test_score_extraction_unordered_list_and_numeric_tolerance():
    expected = json.loads((EXPECTED / "q4_2025_pnl.json").read_text())
    predicted = json.loads(json.dumps(expected))
    # Reverse revenue items and introduce tiny rounding difference within 0.01
    predicted["revenue_items"] = list(reversed(predicted["revenue_items"]))
    predicted["net_income"] = "210.005"

    model = get_schema("pnl").model_validate(predicted)
    score = score_extraction(
        case_id="pnl_pdf_q4_2025",
        schema_name="pnl",
        expected=expected,
        predicted=predicted,
        schema_valid=True,
        invariants=model.check_invariants(),
    )
    assert score.scalar_accuracy == 1.0
    assert score.list_f1 == 1.0
    assert score.invariant_pass_rate == 1.0
    assert score.overall_score == 1.0


class _MockMatrixClient:
    """Returns exact expected JSON for OpenAI/Gemini and slightly imperfect JSON for Ollama."""

    def __init__(self) -> None:
        self.bank = json.loads((EXPECTED / "jan_2025_bank_statement.json").read_text())
        self.bs = json.loads((EXPECTED / "fy2025_balance_sheet.json").read_text())
        self.pnl = json.loads((EXPECTED / "q4_2025_pnl.json").read_text())

    async def complete(self, model, messages, tools=None, response_format=None):
        sys_text = str(messages[0]["content"]).lower()
        if "bank_statement" in sys_text:
            payload = json.loads(json.dumps(self.bank))
        elif "balance_sheet" in sys_text:
            payload = json.loads(json.dumps(self.bs))
        else:
            payload = json.loads(json.dumps(self.pnl))

        # Introduce one deliberate error on ollama to test leaderboard ranking & diff rendering
        if model.startswith("ollama/") and "net_income" in payload:
            payload["net_income"] = "199.00"

        return {
            "content": json.dumps(payload),
            "tool_calls": [],
            "prompt_tokens": 300,
            "completion_tokens": 150,
            "cost_usd": 0.0 if model.startswith("ollama/") else 0.0004,
        }


@pytest.mark.asyncio
async def test_benchmark_runner_and_web_ui(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    cfg = BenchmarkConfig(
        name="Unit Test Benchmark",
        dataset_manifest=str(ROOT / "data" / "eval_set" / "manifest.json"),
        prompts_dir=str(ROOT / "prompts"),
        runs_dir=str(runs_dir),
        models=["gemini/gemini-2.5-flash", "ollama/qwen2.5:14b"],
        prompts=["v1_zero_shot"],
        modes=["single_shot"],
        pdf_modes=["text"],
        use_cache=False,
    )

    run_result, run_dir = await run_benchmark(cfg, client=_MockMatrixClient(), save_outputs=True)
    assert run_dir is not None
    assert (run_dir / "results.json").exists()
    assert (run_dir / "report.html").exists()
    assert len(run_result.leaderboard) == 2
    assert run_result.leaderboard[0].model == "gemini/gemini-2.5-flash"
    assert run_result.leaderboard[0].overall_score == 1.0
    assert run_result.leaderboard[1].overall_score < 1.0

    # Verify FastAPI Web UI endpoints
    app = create_app(runs_dir=runs_dir)
    tc = TestClient(app)

    home = tc.get("/")
    assert home.status_code == 200
    assert "fin-extract" in home.text

    runs_resp = tc.get("/api/runs")
    assert runs_resp.status_code == 200
    runs_list = runs_resp.json()
    assert len(runs_list) == 1
    run_id = runs_list[0]["run_id"]

    detail = tc.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["run_id"] == run_id

    report = tc.get(f"/api/runs/{run_id}/report")
    assert report.status_code == 200
    assert "Model × Prompt Leaderboard" in report.text

    # Verify single extractions endpoint
    ext_dir = runs_dir / "extractions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    sample_ext = run_result.records[0].extraction
    (ext_dir / "20250101_000000_sample.json").write_text(
        sample_ext.model_dump_json(indent=2), encoding="utf-8"
    )
    ext_list = tc.get("/api/extractions")
    assert ext_list.status_code == 200
    assert len(ext_list.json()) == 1
    ext_detail = tc.get("/api/extractions/20250101_000000_sample")
    assert ext_detail.status_code == 200
    assert ext_detail.json()["schema_valid"] is True


@pytest.mark.asyncio
async def test_single_unlabeled_file_benchmark(tmp_path: Path):
    from fin_extract.evals.dataset import EvalCase

    cfg = BenchmarkConfig(
        name="Single Unlabeled File",
        dataset_manifest=str(ROOT / "data" / "eval_set" / "manifest.json"),
        prompts_dir=str(ROOT / "prompts"),
        runs_dir=str(tmp_path / "runs"),
        models=["gemini/gemini-2.5-flash", "ollama/qwen2.5:14b"],
        prompts=["v1_zero_shot"],
        modes=["single_shot"],
        pdf_modes=["text"],
        use_cache=False,
    )
    single_case = EvalCase(
        id="adhoc_pnl",
        name="q4_2025_pnl.pdf (unlabeled)",
        schema_name="pnl",
        document_path=str(ROOT / "data" / "eval_set" / "samples" / "q4_2025_pnl.pdf"),
        expected_path="",
        expected_data={},
    )
    run_result, _ = await run_benchmark(
        cfg, client=_MockMatrixClient(), save_outputs=False, cases_override=[single_case]
    )
    assert len(run_result.records) == 2
    # Gemini passes all invariants (1.0), Ollama breaks net_income invariant (<1.0)
    assert run_result.leaderboard[0].model == "gemini/gemini-2.5-flash"
    assert run_result.leaderboard[0].overall_score == 1.0
    assert run_result.leaderboard[1].overall_score < 1.0
    # Unlabeled records still populate Field / Expected / Predicted / Reason rows for UI
    diffs = run_result.records[0].score.field_diffs
    assert len(diffs) > 0
    assert all(d.expected == "—" for d in diffs)
    assert any(d.field == "net_income" and d.actual == "210.00" for d in diffs)


def test_manifest_with_optional_expected(tmp_path: Path):
    from fin_extract.evals.dataset import load_dataset

    manifest = tmp_path / "manifest.json"
    sample_pdf = ROOT / "data" / "eval_set" / "samples" / "q4_2025_pnl.pdf"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "unlabeled_pnl",
                        "name": "Unlabeled P&L",
                        "schema": "pnl",
                        "document": str(sample_pdf),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    cases = load_dataset(manifest)
    assert len(cases) == 1
    assert cases[0].expected_path == ""
    assert cases[0].expected_data == {}


def test_hitl_validate_and_save_correction(tmp_path: Path):
    from fin_extract.evals.dataset import load_dataset

    runs_dir = tmp_path / "runs"
    eval_dir = tmp_path / "eval_set"
    eval_dir.mkdir(parents=True)
    sample_pdf = ROOT / "data" / "eval_set" / "samples" / "q4_2025_pnl.pdf"
    (eval_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "unlabeled_pnl",
                        "name": "Unlabeled P&L",
                        "schema": "pnl",
                        "document": str(sample_pdf),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    app = create_app(runs_dir=runs_dir, eval_dir=eval_dir)
    tc = TestClient(app)

    pnl_data = json.loads((EXPECTED / "q4_2025_pnl.json").read_text())

    # 1. Live validation catches broken invariant
    broken = dict(pnl_data, net_income="999.00")
    v_res = tc.post("/api/validate", json={"schema_name": "pnl", "payload": broken})
    assert v_res.status_code == 200
    v_body = v_res.json()
    assert v_body["valid"] is True
    assert any(not c["passed"] for c in v_body["invariants"])

    # 2. Save corrected payload as ground truth in eval_set
    c_res = tc.post(
        "/api/corrections",
        json={
            "case_id": "unlabeled_pnl",
            "case_name": "Unlabeled P&L",
            "schema_name": "pnl",
            "document_path": str(sample_pdf),
            "corrected_data": pnl_data,
            "save_to_eval_set": True,
        },
    )
    assert c_res.status_code == 200
    c_body = c_res.json()
    assert c_body["saved"] is True
    assert c_body["manifest_updated"] is True
    assert Path(c_body["correction_path"]).exists()
    assert Path(c_body["expected_path"]).exists()
    assert all(c["passed"] for c in c_body["invariants"])

    # 3. Reloading manifest now includes the newly promoted expected JSON
    reloaded = load_dataset(eval_dir / "manifest.json")
    assert len(reloaded) == 1
    assert reloaded[0].expected_data["net_income"] == "210.00"
