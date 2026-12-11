"""Unit tests for deterministic extraction tools and single_shot / tool_assisted agent loop."""

import json
from pathlib import Path
from typing import Any

import pytest

from fin_extract.ingestion import ingest_document
from fin_extract.llm.agent import extract_document
from fin_extract.llm.prompts import load_prompt
from fin_extract.llm.tools import ExtractionToolExecutor

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "eval_set" / "samples"
EXPECTED = ROOT / "data" / "eval_set" / "expected"


def test_tool_executor_all_tools():
    doc = ingest_document(SAMPLES / "fy2025_balance_sheet.xlsx")
    executor = ExtractionToolExecutor("balance_sheet", doc)

    # 1. sum_decimal
    s = executor.execute("sum_decimal", {"values": ["$1,450", "620", "(100)"]}, turn=1)
    assert s.ok is True
    assert s.result["sum"] == "1970"

    # 2. inspect_document_slice
    sl = executor.execute("inspect_document_slice", {"section_name": "Balance Sheet", "start_line": 1, "end_line": 6}, turn=1)
    assert sl.ok is True
    assert "Acme Analytics" in sl.result["slice"]

    # 3. validate_schema + check_accounting_invariants on broken vs valid payload
    valid_payload = json.loads((EXPECTED / "fy2025_balance_sheet.json").read_text())
    v = executor.execute("validate_schema", {"payload": valid_payload}, turn=1)
    assert v.result["valid"] is True

    inv_ok = executor.execute("check_accounting_invariants", {"payload": valid_payload}, turn=1)
    assert inv_ok.result["all_invariants_passed"] is True

    broken_payload = dict(valid_payload, total_equity="1800")
    inv_bad = executor.execute("check_accounting_invariants", {"payload": broken_payload}, turn=1)
    assert inv_bad.result["all_invariants_passed"] is False


class _FakeToolCallingClient:
    """Mock LLM client that first submits a broken balance sheet, checks invariants, then fixes it."""

    def __init__(self, valid_payload: dict[str, Any]) -> None:
        self.valid_payload = valid_payload
        self.calls = 0

    async def complete(self, model, messages, tools=None, response_format=None):
        self.calls += 1
        if tools and self.calls == 1:
            broken = dict(self.valid_payload, total_equity="1800")
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "check_accounting_invariants",
                        "arguments": json.dumps({"payload": broken}),
                    }
                ],
                "prompt_tokens": 200,
                "completion_tokens": 50,
                "cost_usd": 0.0005,
            }
        return {
            "content": json.dumps(self.valid_payload),
            "tool_calls": [],
            "prompt_tokens": 250,
            "completion_tokens": 120,
            "cost_usd": 0.0008,
        }


@pytest.mark.asyncio
async def test_tool_assisted_self_correction():
    doc = ingest_document(SAMPLES / "fy2025_balance_sheet.xlsx")
    prompt = load_prompt("v2_accounting_rules", prompts_dir=ROOT / "prompts")
    valid_payload = json.loads((EXPECTED / "fy2025_balance_sheet.json").read_text())
    fake_client = _FakeToolCallingClient(valid_payload)

    result = await extract_document(
        document=doc,
        schema_name="balance_sheet",
        model="openai/gpt-4o-mini",
        prompt=prompt,
        mode="tool_assisted",
        client=fake_client,
        use_cache=False,
    )

    assert result.schema_valid is True
    assert result.turns == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "check_accounting_invariants"
    assert result.tool_calls[0].result["all_invariants_passed"] is False
    assert all(c.passed for c in result.invariants)
    assert result.total_tokens == 620
