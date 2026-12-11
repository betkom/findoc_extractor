"""Document ingestion router dispatching by file extension."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fin_extract.ingestion.csv_loader import load_csv
from fin_extract.ingestion.models import IngestedDocument
from fin_extract.ingestion.pdf_loader import load_pdf
from fin_extract.ingestion.xlsx_loader import load_xlsx


def ingest_document(
    path: str | Path,
    pdf_mode: Literal["text", "vision"] = "text",
) -> IngestedDocument:
    """Load a CSV, XLSX, or PDF file into an IngestedDocument."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext == ".csv":
        return load_csv(file_path)
    if ext in {".xlsx", ".xlsm"}:
        return load_xlsx(file_path)
    if ext == ".pdf":
        return load_pdf(file_path, mode=pdf_mode)

    raise ValueError(
        f"Unsupported file extension {ext!r} for {file_path.name}. "
        "Supported formats: .csv, .xlsx, .pdf"
    )
