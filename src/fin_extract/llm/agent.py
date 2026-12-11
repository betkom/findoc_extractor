"""Extraction engine supporting both single_shot and tool_assisted (agentic) modes."""

from __future__ import annotations

import json
import time
from typing import Any, Literal

from pydantic import ValidationError

from fin_extract.ingestion.models import IngestedDocument
from fin_extract.llm.client import (
    ExtractionResult,
    LLMClient,
    ResponseCache,
    build_user_content,
    compute_cache_key,
    extract_json_from_text,
)
from fin_extract.llm.prompts import PromptTemplate
from fin_extract.llm.tools import ExtractionToolExecutor, ToolCallTrace, get_tool_definitions
from fin_extract.schemas.registry import get_schema


async def extract_document(
    document: IngestedDocument,
    schema_name: str,
    model: str,
    prompt: PromptTemplate,
    mode: Literal["single_shot", "tool_assisted"] = "single_shot",
    client: LLMClient | None = None,
    cache: ResponseCache | None = None,
    use_cache: bool = True,
    max_turns: int = 5,
) -> ExtractionResult:
    """Extract structured financial data from an IngestedDocument."""
    cache_key = compute_cache_key(model, prompt.content_hash, mode, schema_name, document)
    if use_cache and cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    llm = client or LLMClient()
    schema_cls = get_schema(schema_name)
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
    doc_text = document.to_prompt_text()

    system_msg, user_msg = prompt.render(
        schema_name=schema_name,
        schema_json=schema_json,
        document_content=doc_text,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": build_user_content(user_msg, document)},
    ]

    executor = ExtractionToolExecutor(schema_name=schema_name, document=document)
    tool_defs = get_tool_definitions() if mode == "tool_assisted" else None

    start_time = time.perf_counter()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0
    tool_traces: list[ToolCallTrace] = []
    notes: list[str] = []
    final_content: str | None = None
    turns = 0

    max_loop = max_turns if mode == "tool_assisted" else 1
    for turn in range(1, max_loop + 1):
        turns = turn
        use_tools_this_turn = tool_defs if (mode == "tool_assisted" and turn < max_loop) else None
        response_format = {"type": "json_object"} if not use_tools_this_turn else None

        try:
            resp = await llm.complete(
                model=model,
                messages=messages,
                tools=use_tools_this_turn,
                response_format=response_format,
            )
        except Exception as exc:
            # Graceful fallback if a model (e.g. an Ollama model) doesn't support tool calling
            if use_tools_this_turn is not None:
                notes.append(f"Tool calling unsupported or failed ({exc}); fell back to single_shot.")
                resp = await llm.complete(
                    model=model,
                    messages=messages,
                    tools=None,
                    response_format={"type": "json_object"},
                )
            else:
                raise

        total_prompt_tokens += resp["prompt_tokens"]
        total_completion_tokens += resp["completion_tokens"]
        total_cost += resp["cost_usd"]

        tcs = resp.get("tool_calls") or []
        if tcs and use_tools_this_turn is not None:
            # Record assistant tool-call message
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.get("content") or "",
                    "tool_calls": [
                        {
                            "id": tc["id"] or f"call_{turn}_{i}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["arguments"]
                                if isinstance(tc["arguments"], str)
                                else json.dumps(tc["arguments"]),
                            },
                        }
                        for i, tc in enumerate(tcs)
                    ],
                }
            )
            for i, tc in enumerate(tcs):
                trace = executor.execute(tc["name"], tc["arguments"], turn=turn)
                tool_traces.append(trace)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"] or f"call_{turn}_{i}",
                        "content": json.dumps(trace.result),
                    }
                )
            continue

        final_content = resp.get("content")
        break

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    parsed_data: dict[str, Any] | None = None
    schema_valid = False
    validation_error: str | None = None
    invariants = []

    try:
        raw_obj = extract_json_from_text(final_content)
        validated = schema_cls.model_validate(raw_obj)
        parsed_data = json.loads(validated.model_dump_json())
        schema_valid = True
        invariants = validated.check_invariants()
    except (ValueError, ValidationError) as exc:
        validation_error = str(exc)
        try:
            parsed_data = extract_json_from_text(final_content)
        except Exception:
            parsed_data = None

    result = ExtractionResult(
        model=model,
        prompt_id=prompt.id,
        prompt_hash=prompt.content_hash,
        mode=mode,
        schema_name=schema_name,
        source_path=document.source_path,
        pdf_mode=document.pdf_mode,
        parsed_data=parsed_data,
        raw_text=final_content,
        schema_valid=schema_valid,
        validation_error=validation_error,
        invariants=invariants,
        tool_calls=tool_traces,
        turns=turns,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        total_tokens=total_prompt_tokens + total_completion_tokens,
        cost_usd=round(total_cost, 6),
        latency_ms=latency_ms,
        cached=False,
        notes=notes,
    )

    if use_cache and cache is not None and schema_valid:
        cache.set(cache_key, result)

    return result
