"""Versioned YAML/Jinja2 prompt template loader."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from jinja2 import Template
from pydantic import BaseModel


class PromptTemplate(BaseModel):
    """A versioned prompt loaded from YAML."""

    id: str
    version: str = "1.0"
    description: str = ""
    system: str
    user_template: str
    content_hash: str
    source_path: str

    def render(
        self,
        schema_name: str,
        schema_json: str,
        document_content: str,
    ) -> tuple[str, str]:
        """Render system and user messages using Jinja2."""
        ctx = {
            "schema_name": schema_name,
            "schema_json": schema_json,
            "document_content": document_content,
        }
        rendered_system = Template(self.system).render(**ctx).strip()
        rendered_user = Template(self.user_template).render(**ctx).strip()
        return rendered_system, rendered_user


def load_prompt(prompt_ref: str | Path, prompts_dir: str | Path = "prompts") -> PromptTemplate:
    """Load a prompt template by ID (from prompts_dir) or explicit file path."""
    ref_path = Path(prompt_ref)
    if ref_path.exists() and ref_path.is_file():
        file_path = ref_path
    else:
        base = Path(prompts_dir)
        candidates = [
            base / f"{prompt_ref}.yaml",
            base / f"{prompt_ref}.yml",
            base / str(prompt_ref),
        ]
        file_path = next((p for p in candidates if p.exists()), None)
        if file_path is None:
            raise FileNotFoundError(
                f"Prompt {prompt_ref!r} not found (checked {candidates})"
            )

    raw_text = file_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid prompt YAML in {file_path}")

    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]
    return PromptTemplate(
        id=str(data.get("id") or file_path.stem),
        version=str(data.get("version", "1.0")),
        description=str(data.get("description", "")),
        system=str(data["system"]),
        user_template=str(data["user_template"]),
        content_hash=digest,
        source_path=str(file_path),
    )
