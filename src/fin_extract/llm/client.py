"""Unified LLM client using the official OpenAI SDK directly against provider endpoints.

Supports OpenAI, Google Gemini, Groq, OpenRouter, and local Ollama without any
third-party wrapper libraries (each provider uses its official OpenAI-compatible API).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from openai import AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field

from fin_extract.ingestion.models import IngestedDocument
from fin_extract.llm.tools import ToolCallTrace
from fin_extract.schemas.base import InvariantCheck

# Approximate USD cost per 1M tokens: (input_per_1m, output_per_1m).
# Free-tier / local models default to (0.0, 0.0).
_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1-nano": (0.10, 0.40),
    "gemini/gemini-2.5-pro": (1.25, 10.00),
    "gemini/gemini-2.5-flash": (0.0, 0.0),  # Free tier on Google AI Studio
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost using local pricing table (0.0 for Ollama and :free models)."""
    if model.startswith(("ollama/", "groq/")) or model.endswith(":free"):
        return 0.0
    in_rate, out_rate = _PRICING_PER_1M.get(model, (0.0, 0.0))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def _resolve_provider(model: str) -> tuple[str, str, str | None]:
    """Resolve 'provider/model_name' -> (api_model_name, api_key, base_url)."""
    if "/" in model:
        provider, model_name = model.split("/", 1)
    else:
        provider, model_name = "openai", model

    provider = provider.lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment/.env")
        return model_name, api_key, None

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment/.env")
        return (
            model_name,
            api_key,
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in environment/.env")
        return model_name, api_key, "https://api.groq.com/openai/v1"

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment/.env")
        return model_name, api_key, "https://openrouter.ai/api/v1"

    if provider == "ollama":
        base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
        return model_name, "ollama", f"{base}/v1"

    raise ValueError(
        f"Unsupported provider {provider!r} in model {model!r}. "
        "Supported prefixes: openai/, gemini/, groq/, openrouter/, ollama/"
    )


class ExtractionResult(BaseModel):
    """Complete result and telemetry for a single document extraction."""

    model: str
    prompt_id: str
    prompt_hash: str
    mode: Literal["single_shot", "tool_assisted"]
    schema_name: str
    source_path: str
    pdf_mode: str | None = None

    parsed_data: dict[str, Any] | None = None
    raw_text: str | None = None
    schema_valid: bool = False
    validation_error: str | None = None
    invariants: list[InvariantCheck] = Field(default_factory=list)

    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    turns: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    notes: list[str] = Field(default_factory=list)


def extract_json_from_text(text: str | None) -> dict[str, Any]:
    """Extract a JSON object from raw LLM text or markdown code fences."""
    if not text or not text.strip():
        raise ValueError("Empty model response")
    cleaned = text.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    for block in fenced:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        parsed = json.loads(cleaned[first_brace : last_brace + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Could not locate a valid JSON object in model output")


def build_user_content(user_text: str, document: IngestedDocument) -> str | list[dict[str, Any]]:
    """Build plain-text or multimodal user content (for PDF vision mode)."""
    images = [s.image_b64 for s in document.sections if s.image_b64]
    if document.pdf_mode == "vision" and images:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for img_b64 in images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                }
            )
        return parts
    return user_text


def compute_cache_key(
    model: str,
    prompt_hash: str,
    mode: str,
    schema_name: str,
    document: IngestedDocument,
) -> str:
    """Compute a deterministic cache key for a document extraction."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(prompt_hash.encode())
    h.update(mode.encode())
    h.update(schema_name.encode())
    h.update((document.pdf_mode or "").encode())
    for sec in document.sections:
        h.update(sec.name.encode())
        h.update(sec.text.encode())
        if sec.image_b64:
            h.update(sec.image_b64[:256].encode())
    return h.hexdigest()[:24]


class ResponseCache:
    """Simple JSON file cache for ExtractionResult objects."""

    def __init__(self, cache_dir: str | Path = "runs/.cache") -> None:
        self.cache_dir = Path(cache_dir)

    def get(self, key: str) -> ExtractionResult | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            result = ExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
            result.cached = True
            return result
        except Exception:
            return None

    def set(self, key: str, result: ExtractionResult) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


class LLMClient:
    """Direct async OpenAI-compatible client for OpenAI, Gemini, Groq, OpenRouter, and Ollama."""

    def __init__(
        self,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        api_model, api_key, base_url = _resolve_provider(model)
        headers = {"X-Title": "fin-extract"} if model.startswith("openrouter/") else None
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
            default_headers=headers,
        )

        kwargs: dict[str, Any] = {
            "model": api_model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif response_format and not model.startswith("ollama/"):
            kwargs["response_format"] = response_format

        try:
            response = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.chat.completions.create(**kwargs)
                    break
                except RateLimitError:
                    if attempt >= self.max_retries:
                        raise
                    await asyncio.sleep(2.0 * (2**attempt))
            assert response is not None
        finally:
            await client.close()

        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)

        message = response.choices[0].message
        tool_calls_raw = message.tool_calls or []
        tool_calls = [
            {
                "id": tc.id or "",
                "name": tc.function.name if tc.function else "",
                "arguments": tc.function.arguments if tc.function else "{}",
            }
            for tc in tool_calls_raw
        ]

        return {
            "content": message.content,
            "tool_calls": tool_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost,
        }


# Backwards-compatible alias
LiteLLMClient = LLMClient
