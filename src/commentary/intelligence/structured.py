"""Untrusted LLM JSON -> validated objects.  generate -> parse -> validate -> limited retry -> failure artifact.

A malformed reply never crashes the project: after the allowed retries we write what happened to
logs/llm_failures/ and return None, and the caller decides what "no answer" means.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from commentary.logging_setup import get_logger
from commentary.providers.base import LLMProvider

T = TypeVar("T", bound=BaseModel)
_log = get_logger("LLM")

# Only keywords that are safe for grammar-constrained decoding; everything else is enforced by pydantic afterwards.
# String minLength/maxLength are deliberately NOT passed on: llama.cpp expands a length bound into that many nested
# grammar rules, and a 1200-character limit made it reject the whole grammar (then crash on a null pointer).
_KEEP = {"type", "properties", "required", "items", "enum", "anyOf", "const", "minItems", "maxItems"}


def inline_schema(schema: dict) -> dict:
    """Pydantic JSON schema -> a flat, ref-free schema suitable for grammar-constrained decoding."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].split("/")[-1]])
        out = {}
        for key, value in node.items():
            if key == "properties":
                out[key] = {name: walk(sub) for name, sub in value.items()}
            elif key in _KEEP:
                out[key] = walk(value)
        return out

    return walk(schema)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_reply(raw: str) -> object:
    text = _FENCE.sub("", raw.strip()).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def generate_structured(
    llm: LLMProvider,
    model_cls: type[T],
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    failure_dir: Path | None,
    tag: str,
) -> T | None:
    schema = inline_schema(model_cls.model_json_schema())
    convo = list(messages)
    attempts: list[dict] = []
    for attempt in range(max_retries + 1):
        raw = llm.generate(convo, schema=schema, max_tokens=max_tokens, temperature=temperature)
        _log.debug("%s: raw reply (attempt %d): %s", tag, attempt + 1, raw[:3000])
        try:
            return model_cls.model_validate(parse_json_reply(raw))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            problem = _short_error(exc)
            attempts.append({"attempt": attempt, "raw": raw, "error": problem})
            _log.warning("%s: invalid reply on attempt %d/%d: %s", tag, attempt + 1, max_retries + 1, problem)
            convo = convo + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That reply was invalid: {problem}\nReturn ONLY corrected JSON that matches the required structure."},
            ]
    if failure_dir is not None:
        failure_dir.mkdir(parents=True, exist_ok=True)
        (failure_dir / f"{tag}.json").write_text(json.dumps({"tag": tag, "messages": messages, "attempts": attempts}, indent=2), encoding="utf-8")
        _log.warning("%s: gave up; details in %s", tag, failure_dir / f"{tag}.json")
    return None


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:4])
    return str(exc)[:300]
