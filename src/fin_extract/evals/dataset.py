"""Golden evaluation dataset loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """Single golden evaluation test case."""

    id: str
    name: str
    schema_name: str
    document_path: str
    expected_path: str
    expected_data: dict[str, Any]
    tags: list[str] = Field(default_factory=list)


def load_dataset(manifest_path: str | Path) -> list[EvalCase]:
    """Load golden evaluation cases from a manifest.json file."""
    manifest = Path(manifest_path)
    if not manifest.exists():
        raise FileNotFoundError(f"Eval dataset manifest not found: {manifest}")

    raw = json.loads(manifest.read_text(encoding="utf-8"))
    base_dir = manifest.parent
    cases: list[EvalCase] = []

    for item in raw.get("cases", []):
        doc_path = (base_dir / item["document"]).resolve()
        exp_ref = item.get("expected")
        if exp_ref:
            exp_path_obj = (base_dir / exp_ref).resolve()
            exp_path = str(exp_path_obj)
            expected_data = json.loads(exp_path_obj.read_text(encoding="utf-8"))
        else:
            exp_path = ""
            expected_data = {}
        cases.append(
            EvalCase(
                id=str(item["id"]),
                name=str(item.get("name", item["id"])),
                schema_name=str(item["schema"]),
                document_path=str(doc_path),
                expected_path=exp_path,
                expected_data=expected_data,
                tags=list(item.get("tags", [])),
            )
        )

    return cases
