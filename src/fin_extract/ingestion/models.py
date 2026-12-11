"""Data structures for ingested financial documents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentSection(BaseModel):
    """A logical section of a document (a PDF page, an Excel sheet, or a CSV file)."""

    name: str
    index: int
    text: str
    row_count: int | None = None
    image_b64: str | None = Field(
        default=None, description="Base64-encoded PNG image for vision mode"
    )


class IngestedDocument(BaseModel):
    """Normalized representation of a CSV, XLSX, or PDF file."""

    source_path: str
    file_type: Literal["csv", "xlsx", "pdf"]
    pdf_mode: Literal["text", "vision"] | None = None
    sections: list[DocumentSection] = Field(default_factory=list)

    def to_prompt_text(self, max_chars: int = 80_000) -> str:
        """Render all sections as a single readable text block for LLM prompts."""
        parts: list[str] = []
        for sec in self.sections:
            header = f"=== {sec.name} ==="
            parts.append(f"{header}\n{sec.text.strip()}")
        combined = "\n\n".join(parts)
        if len(combined) > max_chars:
            truncated_note = (
                f"\n\n... [TRUNCATED: showing first {max_chars} of {len(combined)} chars. "
                "Use inspect_document_slice tool to inspect specific sections/lines.]"
            )
            return combined[:max_chars] + truncated_note
        return combined

    def get_slice(
        self,
        section_name: str | None = None,
        start_line: int = 1,
        end_line: int = 100,
    ) -> str:
        """Return a 1-indexed line slice of a section (used by tool-calling agents)."""
        target = None
        if section_name:
            needle = section_name.strip().lower()
            for sec in self.sections:
                if sec.name.lower() == needle or needle in sec.name.lower():
                    target = sec
                    break
        elif self.sections:
            target = self.sections[0]

        if target is None:
            available = ", ".join(s.name for s in self.sections)
            return f"Section {section_name!r} not found. Available sections: {available}"

        lines = target.text.splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(len(lines), max(start_idx, end_line))
        numbered = [
            f"{i + 1}: {line}" for i, line in enumerate(lines[start_idx:end_idx], start=start_idx)
        ]
        header = (
            f"Section: {target.name} (lines {start_idx + 1}-{end_idx} of {len(lines)})"
        )
        return header + "\n" + "\n".join(numbered)

    def list_sections(self) -> list[dict[str, object]]:
        return [
            {
                "name": s.name,
                "index": s.index,
                "line_count": len(s.text.splitlines()),
                "has_image": s.image_b64 is not None,
            }
            for s in self.sections
        ]
