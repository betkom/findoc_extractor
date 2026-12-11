"""CSV document loader with delimiter/encoding detection."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from fin_extract.ingestion.models import DocumentSection, IngestedDocument


def _rows_to_markdown(rows: list[list[str]]) -> str:
    """Format 2D cell rows as a clean Markdown table."""
    non_empty = [r for r in rows if any(cell.strip() for cell in r)]
    if not non_empty:
        return ""
    width = max(len(r) for r in non_empty)
    padded = [r + [""] * (width - len(r)) for r in non_empty]
    escaped = [[c.replace("\n", " ").replace("|", "\\|").strip() for c in r] for r in padded]

    header = "| " + " | ".join(escaped[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(row) + " |" for row in escaped[1:]]
    return "\n".join([header, sep, *body])


def load_csv(path: str | Path) -> IngestedDocument:
    """Load a CSV file into a normalized IngestedDocument."""
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()

    text = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        reader = csv.reader(io.StringIO(text), dialect)
    except csv.Error:
        reader = csv.reader(io.StringIO(text))

    rows = list(reader)
    markdown = _rows_to_markdown(rows)

    return IngestedDocument(
        source_path=str(file_path),
        file_type="csv",
        sections=[
            DocumentSection(
                name=file_path.name,
                index=0,
                text=markdown,
                row_count=len(rows),
            )
        ],
    )
