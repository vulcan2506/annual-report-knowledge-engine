"""KeyBERT keyword extraction with a safe deterministic fallback.

The reference Stage 1 uses KeyBERT + a sentence-transformer embedding model.
We keep that showcase path, but never make indexing depend on a model download:
if ``keybert``/``sentence-transformers`` or the model is unavailable, the
caller falls back to its lexical keyword extractor.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

log = logging.getLogger(__name__)

_MODEL = os.getenv("KEYBERT_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
_embedder = None
_keybert = None
_failed = False


def _table_text(text: str) -> str:
    if not text.lstrip().startswith("{"):
        return text
    values: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            values.extend(str(value) for value in row.values() if str(value).strip())
    return " ".join(values)


def is_available() -> bool:
    if _failed:
        return False
    try:
        import keybert  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load():
    global _embedder, _keybert, _failed
    if _keybert is not None or _failed:
        return _keybert
    try:
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer

        log.info("Loading KeyBERT embedder: %s", _MODEL)
        _embedder = SentenceTransformer(_MODEL, device="cpu")
        _keybert = KeyBERT(model=_embedder)
        return _keybert
    except Exception as exc:  # model download / package missing
        log.warning("KeyBERT unavailable, using lexical keywords: %s", exc)
        _failed = True
        _keybert = None
        return None


def extract_keywords_batch(
    texts: list[str], top_n: int = 8, batch_size: int = 16
) -> list[Optional[list[str]]]:
    """Return one keyword list per text, or ``None`` when KeyBERT is unavailable."""
    model = _load()
    if model is None:
        return [None] * len(texts)

    prepared = [_table_text(text) for text in texts]
    all_keywords: list[Optional[list[str]]] = []
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start : start + batch_size]
        try:
            results = model.extract_keywords(
                batch,
                keyphrase_ngram_range=(1, 2),
                stop_words="english",
                use_mmr=True,
                diversity=0.5,
                top_n=top_n,
            )
            if batch and results and not isinstance(results[0], list):
                results = [results]
            all_keywords.extend(
                [[str(keyword) for keyword, _score in row] for row in results]
            )
        except Exception as exc:
            log.warning("KeyBERT batch failed: %s", exc)
            all_keywords.extend([None] * len(batch))
    return all_keywords


def unload() -> None:
    global _embedder, _keybert
    _embedder = None
    _keybert = None
