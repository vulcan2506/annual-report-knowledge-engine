"""Synthetic Q&A generation for the retrieval layer.

Mirrors the reference pipeline's ``generate_group_qna`` stage: each indexed
chunk can carry grounded question/answer pairs, which become their own HNSW /
Chroma nodes scoped to that chunk. The point is not to answer from the Q&A
directly; it is to give narrow, specific questions another high-precision route
into the right chunk.

Q&A generation uses the same provider selected for answering (OpenAI, Gemini,
or Anthropic). Eligible chunks follow a length-based question budget and one
retry; unavailable providers leave Q&A empty and report the error rather than
inserting template-generated pairs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

_QNA_CACHE_VERSION = "annual-report-qna-v2"
_QNA_PARALLEL_SLOTS = 6
_SYSTEM = (
    "You are a financial analyst who reads corporate annual reports with genuine "
    "curiosity. Explore why disclosed changes occurred, how financial policies or "
    "mechanisms work, and what reported trends imply. Use only the supplied report "
    "text; never invent facts or infer causes the report does not state."
)
_PROMPT = """Read this {doc_purpose} text about "{topic}" and generate {n} Q&A pairs
that explore WHY a reported change occurred, HOW a disclosed policy or financial
mechanism works, or WHAT the figures imply for company performance.

Rules:
- Prefer "why", "how", or "what does this imply" questions over pure lookups.
- For table-only evidence, ask what the comparison or reported relationship shows.
- Answers should be 2-3 sentences with brief reasoning before the conclusion.
- Preserve figures, units, entities, and reporting periods exactly.
- Do not infer a cause unless the text explicitly states it.
- If the text is too short for {n} useful questions, generate fewer; do not pad.
- Output ONLY a JSON array of objects with keys "q" and "a".

TOPIC: {topic}
TEXT:
{text}

OUTPUT (JSON array only, max {n} pairs):"""


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]


def _parse_pairs(raw: str) -> list[dict[str, str]]:
    text = re.sub(r"```(?:json)?|```", "", raw or "").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []
    pairs = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        question = str(item.get("q", "")).strip()
        answer = str(item.get("a", "")).strip()
        if question and answer:
            pairs.append({"q": question, "a": answer})
    return pairs


def _cache_key(chunk: dict[str, Any]) -> str:
    return _hash(
        f"{_QNA_CACHE_VERSION}|{chunk.get('section_header', '')}|"
        f"{chunk.get('page_range', '')}|{str(chunk.get('text', ''))[:2000]}"
    )


def _pair_count(word_count: int, maximum: int) -> int:
    return min(maximum, max(1, word_count // 40))


def _build_prompt(chunk: dict[str, Any], count: int) -> str:
    text = str(chunk.get("text") or "")[:2000]
    return _PROMPT.format(
        doc_purpose="corporate annual report",
        topic=chunk.get("master_label")
        or chunk.get("section_header")
        or "this section",
        text=text,
        n=count,
    )


def _load_cache(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(path: Path, cache: dict[str, list[dict[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _generate_batch(
    provider: Any, prompts: list[str]
) -> tuple[list[str], dict[int, str]]:
    results = [""] * len(prompts)
    failures: dict[int, str] = {}

    def generate(index: int, prompt: str) -> tuple[int, str]:
        return index, provider.complete(_SYSTEM, prompt, 500)

    with ThreadPoolExecutor(max_workers=_QNA_PARALLEL_SLOTS) as executor:
        futures = {
            executor.submit(generate, index, prompt): index
            for index, prompt in enumerate(prompts)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                result_index, result = future.result()
                results[result_index] = result
            except Exception as exc:
                failures[index] = type(exc).__name__
                log.warning(
                    "Q&A generation failed for prompt %s (%s)",
                    index,
                    type(exc).__name__,
                )
    return results, failures


def generate_qna(
    chunks: list[dict[str, Any]],
    *,
    output_dir: str | Path,
    provider_name: Optional[str] = None,
    max_chunks: Optional[int] = None,
    per_chunk: int = 3,
    enabled: bool = True,
) -> dict[str, Any]:
    """Generate batched, grounded Q&A for every eligible chunk."""
    output_dir = Path(output_dir)
    cache_path = output_dir / "qna_cache.json"
    cache = _load_cache(cache_path)

    for chunk in chunks:
        chunk.setdefault("qna", [])

    if not enabled:
        return {
            "enabled": False,
            "generated": 0,
            "cached": 0,
            "chunks_with_qna": sum(1 for chunk in chunks if chunk.get("qna")),
            "total_pairs": sum(len(chunk.get("qna") or []) for chunk in chunks),
        }

    candidates = [
        chunk
        for chunk in chunks
        if len(str(chunk.get("text", "")).split()) >= 20
    ]
    if max_chunks is not None:
        candidates = candidates[: max(0, max_chunks)]

    prompts: list[str] = []
    selected: list[tuple[dict[str, Any], str, int]] = []
    cached = 0
    for chunk in candidates:
        word_count = len(str(chunk.get("text", "")).split())
        count = _pair_count(word_count, per_chunk)
        key = _cache_key(chunk)
        if key in cache and cache[key]:
            chunk["qna"] = cache[key][:count]
            cached += 1
            continue
        selected.append((chunk, key, count))
        prompts.append(_build_prompt(chunk, count))

    provider = None
    provider_error = ""
    generated = 0
    if selected:
        try:
            from providers import get_provider, provider_catalog

            catalog = {item["id"]: item for item in provider_catalog()}
            selected_provider = (provider_name or "").strip().lower()
            provider_info = catalog.get(selected_provider) if selected_provider else None
            if provider_info is None:
                provider = get_provider(provider_name)
                selected_provider = provider.name
                provider_info = catalog.get(selected_provider)
            else:
                provider = get_provider(selected_provider)
            if provider_info and not provider_info["configured"]:
                raise RuntimeError(
                    f"{provider_info['label']} key is not configured in .env"
                )
        except Exception as exc:
            provider_error = str(exc)
            log.warning("Q&A provider unavailable (%s)", type(exc).__name__)
            provider = None

    if provider is not None and selected:
        raw_outputs, first_failures = _generate_batch(provider, prompts)
        retry_indices: list[int] = []
        parsed_results: list[list[dict[str, str]]] = [[] for _ in selected]

        for index, raw in enumerate(raw_outputs):
            pairs = _parse_pairs(raw)[: selected[index][2]]
            if pairs:
                parsed_results[index] = pairs
            else:
                retry_indices.append(index)

        retry_failures: dict[int, str] = {}
        if retry_indices:
            retry_outputs, retry_failures = _generate_batch(
                provider, [prompts[index] for index in retry_indices]
            )
            for retry_batch_index, raw in enumerate(retry_outputs):
                selected_index = retry_indices[retry_batch_index]
                parsed_results[selected_index] = _parse_pairs(raw)[
                    : selected[selected_index][2]
                ]

        for (chunk, key, _), pairs in zip(selected, parsed_results):
            if pairs:
                chunk["qna"] = pairs
                cache[key] = pairs
                generated += 1

        failed_count = sum(not pairs for pairs in parsed_results)
        if failed_count:
            failure_types = sorted(
                set(first_failures.values()) | set(retry_failures.values())
            )
            provider_error = (
                f"Q&A generation failed for {failed_count} chunk(s) after one retry"
            )
            if failure_types:
                provider_error += f" ({', '.join(failure_types)})"
            log.error(provider_error)

    if generated:
        _save_cache(cache_path, cache)

    return {
        "enabled": True,
        "provider": getattr(provider, "name", None),
        "model": getattr(provider, "model", None) if generated else None,
        "provider_error": provider_error,
        "generated": generated,
        "cached": cached,
        "chunks_with_qna": sum(1 for chunk in chunks if chunk.get("qna")),
        "total_pairs": sum(len(chunk.get("qna") or []) for chunk in chunks),
    }
