"""Answer orchestration: retrieve -> evidence-only prompt -> citation check.

Every returned answer either carries verified page/excerpt citations that map
back to real retrieved chunks, or is the exact refusal string.
"""

from __future__ import annotations

import re
from typing import Any

from config import MAX_OUTPUT_TOKENS, REFUSAL, TOP_K
from providers.base import LLMProvider

from .retrieve import Retriever as LegacyRetriever
from .retrieve import has_exact_row_match as legacy_exact_row_match
from .retrieve import make_excerpt as legacy_make_excerpt

_CITE_RE = re.compile(r"\[{1,2}\s*E\s*(\d+)\s*\]{1,2}", re.I)
_REFUSAL_RE = re.compile(re.escape(REFUSAL), re.I)

_SYSTEM = f"""You are a financial-document analyst answering questions about a single annual report.

STRICT RULES
1. Use ONLY the numbered EVIDENCE blocks provided. Never use outside knowledge.
2. Every factual claim must be followed by its evidence tag, e.g. [[E1]] or [[E2]].
3. Quote numbers exactly as they appear, with the same commas/units, and state the period.
4. Treat "FY2024", "FY24" and a table column headed "2024" as the same period. If the requested line item and a matching year column are present, answer from that cell even if the surrounding wording differs.
5. If both consolidated and standalone figures are present, prefer consolidated unless the question asks for standalone. If only one scope is present, answer from it and name that scope.
6. If the evidence does not clearly contain the answer, reply with EXACTLY this line and nothing else:
{REFUSAL}
7. For numeric answers, cite the block that actually contains the number (usually a table row), not background prose.
8. Do not speculate, estimate, or combine partial numbers. Keep the answer under 140 words.
"""


def _format_evidence(evidence: list[dict[str, Any]]) -> str:
    blocks = []
    for item in evidence:
        chunk = item["chunk"]
        blocks.append(
            f"[{item['tag']}] type={chunk['type']} | "
            f"page={chunk['page_start']} | scope={chunk.get('scope') or 'unspecified'} | "
            f"section={chunk.get('section', '')}\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def _is_stage1_chunks(chunks: list[dict[str, Any]]) -> bool:
    return bool(chunks) and "chunk_id" in chunks[0] and "section_header" in chunks[0]


class AnswerEngine:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        provider: LLMProvider,
        *,
        index_dir: str | None = None,
    ):
        self.provider = provider
        self.stage1 = _is_stage1_chunks(chunks)

        if self.stage1:
            # Prefer the built index (HNSW + Chroma + BM25); fall back to an
            # in-memory BM25 index over the same Stage 1 chunks.
            from retrieval_layer.retriever import Retriever as LayerRetriever
            from retrieval_layer.retriever import (
                has_exact_row_match as layer_exact_row_match,
            )
            from retrieval_layer.retriever import make_excerpt as layer_make_excerpt

            if index_dir:
                try:
                    self.retriever = LayerRetriever(index_dir=index_dir)
                except Exception:
                    self.retriever = LayerRetriever.from_chunks(chunks)
            else:
                self.retriever = LayerRetriever.from_chunks(chunks)
            self._exact_row_match = layer_exact_row_match
            self._make_excerpt = layer_make_excerpt
        else:
            self.retriever = LegacyRetriever(chunks)
            self._exact_row_match = legacy_exact_row_match
            self._make_excerpt = legacy_make_excerpt

    def _refuse(self, reason: str = "no_evidence") -> dict[str, Any]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "reason": reason,
            "citations": [],
            "evidence": [],
            "provider": self.provider.name,
            "model": self.provider.model,
        }

    def answer(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            return self._refuse("empty_question")

        hits = self.retriever.search(question, k=TOP_K)
        if not hits:
            return self._refuse("no_retrieval_hits")

        evidence = [
            {"tag": f"E{i}", "score": hit["score"], "chunk": hit["chunk"]}
            for i, hit in enumerate(hits, start=1)
        ]
        strong_match = self._exact_row_match(
            [item["chunk"] for item in evidence], question
        )

        def generate(items: list[dict[str, Any]], directive: str = "") -> str:
            prompt = (
                f"QUESTION:\n{question}\n\n"
                f"EVIDENCE:\n{_format_evidence(items)}\n\n"
                "Answer using only the evidence above and cite tags for every claim."
            )
            if directive:
                prompt += f"\n\n{directive}"
            return (self.provider.complete(_SYSTEM, prompt, MAX_OUTPUT_TOKENS) or "").strip()

        try:
            raw = generate(evidence)
        except Exception as exc:  # surface provider errors without crashing the API
            return {
                "answer": f"Provider error: {exc}",
                "refused": False,
                "error": True,
                "citations": [],
                "evidence": [],
                "provider": self.provider.name,
                "model": self.provider.model,
            }

        retried = False
        retry_directive = (
            "The evidence contains the exact matching table row. Read the value "
            "from that row, answer with it, and cite the block. Do not refuse."
        )

        # A model occasionally false-refuses even when the row is present. Retry
        # once with a narrower evidence set, but only for an exact row match so
        # genuine "not found" questions never trigger extra calls.
        if (not raw or _REFUSAL_RE.search(raw)) and strong_match:
            retried = True
            try:
                retry = generate(evidence[:4], retry_directive)
            except Exception:
                retry = ""
            if retry and not _REFUSAL_RE.search(retry):
                raw = retry
                evidence = evidence[:4]

        if not raw or _REFUSAL_RE.search(raw):
            return self._refuse("model_refused")

        def parse_tags(text: str, items: list[dict[str, Any]]):
            by_tag = {item["tag"].upper(): item for item in items}
            tags: list[str] = []
            for match in _CITE_RE.finditer(text):
                tag = f"E{match.group(1)}".upper()
                if tag in by_tag and tag not in tags:
                    tags.append(tag)
            return by_tag, tags

        by_tag, cited_tags = parse_tags(raw, evidence)

        if not cited_tags and strong_match and not retried:
            try:
                retry = generate(evidence[:4], retry_directive)
            except Exception:
                retry = ""
            if retry and not _REFUSAL_RE.search(retry):
                by_tag, cited_tags = parse_tags(retry, evidence)
                if cited_tags:
                    raw = retry
                    evidence = evidence[:4]
                    by_tag, cited_tags = parse_tags(raw, evidence)

        if not cited_tags:
            # No verifiable citation means the contract cannot be met.
            return self._refuse("missing_valid_citation")

        citations = []
        for tag in cited_tags:
            chunk = by_tag[tag]["chunk"]
            citations.append(
                {
                    "tag": tag,
                    "page": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "section": chunk.get("section", ""),
                    "type": chunk["type"],
                    "excerpt": self._make_excerpt(chunk, question),
                }
            )

        # Strip citation markers from the prose; they live in the citations panel.
        clean = _CITE_RE.sub("", raw).strip()
        clean = re.sub(r"[ \t]+([.,;:])", r"\1", clean)
        clean = re.sub(r"\n{3,}", "\n\n", clean)

        return {
            "answer": clean,
            "refused": False,
            "reason": "ok",
            "citations": citations,
            "evidence": [
                {
                    "tag": item["tag"],
                    "page": item["chunk"]["page_start"],
                    "score": item["score"],
                    "type": item["chunk"]["type"],
                }
                for item in evidence
            ],
            "provider": self.provider.name,
            "model": self.provider.model,
        }
