"""Deterministic tools exposed to LLMs during tool-assisted financial extraction."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ValidationError

from fin_extract.ingestion.models import IngestedDocument
from fin_extract.schemas.base import _parse_decimal
from fin_extract.schemas.registry import get_schema


class ToolCallTrace(BaseModel):
    """Record of a single tool invocation during extraction."""

    turn: int
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    latency_ms: float
    ok: bool = True


def get_tool_definitions() -> list[dict[str, Any]]:
    """Return OpenAI/LiteLLM-compatible tool schemas for financial extraction."""
    return [
        {
            "type": "function",
            "function": {
                "name": "validate_schema",
                "description": (
                    "Validate a candidate extracted JSON object against the target Pydantic "
                    "financial schema. Returns whether it is valid and any field/type errors."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "payload": {
                            "type": "object",
                            "description": "Candidate extracted financial JSON object to validate.",
                        }
                    },
                    "required": ["payload"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_accounting_invariants",
                "description": (
                    "Validate the candidate extracted JSON and run exact Decimal accounting "
                    "reconciliation checks (e.g., Assets == Liabilities + Equity, "
                    "opening_balance + transactions == closing_balance, Revenue - COGS == Gross Profit). "
                    "Returns exact deltas for any mismatches."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "payload": {
                            "type": "object",
                            "description": "Candidate extracted financial JSON object to verify.",
                        }
                    },
                    "required": ["payload"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sum_decimal",
                "description": (
                    "Compute the exact Decimal sum of a list of numeric strings (handles currency "
                    "symbols, commas, and accounting parentheses like '(1,200.50)')."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "values": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of numbers to sum.",
                        }
                    },
                    "required": ["values"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_document_slice",
                "description": (
                    "Read a specific section (PDF page, Excel sheet, or CSV) and 1-indexed line "
                    "range of the source document. Use this to verify details or read truncated sections."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_name": {
                            "type": "string",
                            "description": "Section name (e.g. 'Page 1', 'Sheet: P&L'). Omit for first section.",
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "1-indexed start line (default 1).",
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "1-indexed end line (default 100).",
                        },
                    },
                },
            },
        },
    ]


class ExtractionToolExecutor:
    """Executes deterministic financial extraction tools bound to a schema and document."""

    def __init__(self, schema_name: str, document: IngestedDocument) -> None:
        self.schema_name = schema_name
        self.schema_cls = get_schema(schema_name)
        self.document = document

    def execute(self, tool_name: str, raw_arguments: str | dict[str, Any], turn: int) -> ToolCallTrace:
        start = time.perf_counter()
        try:
            if isinstance(raw_arguments, str):
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            else:
                args = dict(raw_arguments)
        except json.JSONDecodeError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            return ToolCallTrace(
                turn=turn,
                tool_name=tool_name,
                arguments={"raw": str(raw_arguments)},
                result={"error": f"Invalid JSON arguments: {exc}"},
                latency_ms=round(elapsed, 2),
                ok=False,
            )

        ok = True
        try:
            if tool_name == "validate_schema":
                result = self._validate_schema(args.get("payload"))
            elif tool_name == "check_accounting_invariants":
                result = self._check_invariants(args.get("payload"))
            elif tool_name == "sum_decimal":
                result = self._sum_decimal(args.get("values", []))
            elif tool_name == "inspect_document_slice":
                result = self._inspect_slice(
                    section_name=args.get("section_name"),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 100)),
                )
            else:
                ok = False
                result = {"error": f"Unknown tool: {tool_name}"}
        except Exception as exc:
            ok = False
            result = {"error": f"{type(exc).__name__}: {exc}"}

        elapsed = (time.perf_counter() - start) * 1000
        return ToolCallTrace(
            turn=turn,
            tool_name=tool_name,
            arguments=args,
            result=result,
            latency_ms=round(elapsed, 2),
            ok=ok,
        )

    def _validate_schema(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {"valid": False, "errors": ["payload must be a JSON object"]}
        try:
            self.schema_cls.model_validate(payload)
            return {"valid": True, "errors": []}
        except ValidationError as exc:
            errors = [
                {
                    "loc": ".".join(str(p) for p in err["loc"]),
                    "msg": err["msg"],
                    "type": err["type"],
                }
                for err in exc.errors()
            ]
            return {"valid": False, "errors": errors}

    def _check_invariants(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {"valid": False, "error": "payload must be a JSON object"}
        try:
            model = self.schema_cls.model_validate(payload)
        except ValidationError as exc:
            return {
                "valid": False,
                "schema_errors": [
                    {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]}
                    for e in exc.errors()
                ],
                "checks": [],
            }
        checks = model.check_invariants()
        passed = sum(1 for c in checks if c.passed)
        return {
            "valid": True,
            "all_invariants_passed": passed == len(checks),
            "passed_count": passed,
            "total_count": len(checks),
            "checks": [c.model_dump() for c in checks],
        }

    def _sum_decimal(self, values: list[Any]) -> dict[str, Any]:
        total = Decimal("0")
        parsed: list[str] = []
        for v in values:
            dec = _parse_decimal(v)
            if dec is not None:
                total += dec
                parsed.append(str(dec))
        return {"count": len(parsed), "sum": str(total)}

    def _inspect_slice(
        self,
        section_name: str | None,
        start_line: int,
        end_line: int,
    ) -> dict[str, Any]:
        return {
            "available_sections": self.document.list_sections(),
            "slice": self.document.get_slice(section_name, start_line, end_line),
        }
