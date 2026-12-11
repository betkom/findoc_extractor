"""PDF document loader supporting both text+table extraction and vision (PNG) mode."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Literal

import pdfplumber

from fin_extract.ingestion.csv_loader import _rows_to_markdown
from fin_extract.ingestion.models import DocumentSection, IngestedDocument


def _extract_page_text_and_tables(page: pdfplumber.page.Page) -> str:
    """Extract readable text plus any detected tables from a pdfplumber page."""
    parts: list[str] = []
    text = (page.extract_text(layout=True) or "").strip()
    if text:
        parts.append(text)

    tables = page.extract_tables() or []
    for t_idx, table in enumerate(tables, start=1):
        cleaned_rows = [
            [(cell or "").strip() for cell in row]
            for row in table
            if row and any(cell and str(cell).strip() for cell in row)
        ]
        if cleaned_rows:
            md = _rows_to_markdown(cleaned_rows)
            if md:
                parts.append(f"\n[Detected Table {t_idx}]\n{md}")

    return "\n\n".join(parts).strip()


def load_pdf(
    path: str | Path,
    mode: Literal["text", "vision"] = "text",
    dpi: int = 150,
    max_pages: int | None = None,
) -> IngestedDocument:
    """Load a PDF in either 'text' mode or 'vision' mode (renders pages to PNG)."""
    file_path = Path(path)
    sections: list[DocumentSection] = []

    with pdfplumber.open(file_path) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for idx, page in enumerate(pages):
            content = _extract_page_text_and_tables(page)
            img_b64: str | None = None
            if mode == "vision":
                buf = io.BytesIO()
                page.to_image(resolution=dpi).original.save(buf, format="PNG")
                img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            sections.append(
                DocumentSection(
                    name=f"Page {idx + 1}",
                    index=idx,
                    text=content,
                    image_b64=img_b64,
                )
            )

    return IngestedDocument(
        source_path=str(file_path),
        file_type="pdf",
        pdf_mode=mode,
        sections=sections,
    )
