"""Multi-sheet Excel (XLSX) document loader."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl

from fin_extract.ingestion.csv_loader import _rows_to_markdown
from fin_extract.ingestion.models import DocumentSection, IngestedDocument


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def load_xlsx(path: str | Path) -> IngestedDocument:
    """Load an XLSX workbook, extracting each non-empty sheet as a section."""
    file_path = Path(path)
    wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    sections: list[DocumentSection] = []

    try:
        for idx, sheet_name in enumerate(wb.sheetnames):
            ws = wb[sheet_name]
            rows: list[list[str]] = []
            for raw_row in ws.iter_rows(values_only=True):
                formatted = [_format_cell(c) for c in raw_row]
                if any(formatted):
                    rows.append(formatted)
            if not rows:
                continue
            markdown = _rows_to_markdown(rows)
            sections.append(
                DocumentSection(
                    name=f"Sheet: {sheet_name}",
                    index=idx,
                    text=markdown,
                    row_count=len(rows),
                )
            )
    finally:
        wb.close()

    return IngestedDocument(
        source_path=str(file_path),
        file_type="xlsx",
        sections=sections,
    )
