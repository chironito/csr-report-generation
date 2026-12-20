"""Retrieval over the chunk store, with reranking and context assembly.

Search matches child chunks (sub-sections, tables, TFL records) and then
promotes their parents so the authoring agent sees whole sections. When an
instruction carries explicit references (titles/sub-titles/table numbers),
hits whose number or title matches those references are boosted: this is the
deterministic rerank pass. The agent can also ask for a rewritten-query
retrieval when it deems the context insufficient (see AuthoringAgent).
"""
from __future__ import annotations

import re

from ..index.chunking import Chunk


class ContextBundle:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.text = ""
        self.query = ""

    def __bool__(self) -> bool:
        return bool(self.chunks)


class Retriever:
    def __init__(self, store, llm, cfg):
        self.store = store
        self.llm = llm
        self.cfg = cfg

    # -- search -----------------------------------------------------------

    def search(self, query: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        k = k or self.cfg.retrieval.top_k
        embedding = self.llm.embed([query])[0]
        return self.store.search(embedding, k=k)

    def rerank(self, query: str, hits: list[tuple[Chunk, float]],
               refs: list[str]) -> list[tuple[Chunk, float]]:
        """Boost hits whose number/title matches the explicit references."""
        if not refs:
            return hits
        ref_tokens = set()
        ref_numbers = set()
        for ref in refs:
            ref_tokens.update(t for t in re.findall(r"[a-z0-9]+", ref.lower()) if len(t) > 2)
            m = re.match(r"^(\d+(?:\.\d+)*)", ref.strip())
            if m:
                ref_numbers.add(m.group(1))

        def boost(item: tuple[Chunk, float]) -> float:
            chunk, score = item
            gain = 0.0
            head = f"{chunk.number} {chunk.title} {chunk.subtitle}".lower()
            if chunk.number and chunk.number in ref_numbers:
                gain += self.cfg.retrieval.rerank_ref_boost
            tokens = set(re.findall(r"[a-z0-9]+", head))
            overlap = len(tokens & ref_tokens)
            if overlap:
                gain += min(self.cfg.retrieval.rerank_ref_boost,
                            0.02 * overlap)
            return score + gain

        return sorted(hits, key=boost, reverse=True)

    # -- context assembly ----------------------------------------------------

    def build_context(self, query: str, refs: list[str] | None = None,
                      k: int | None = None, exclude_ids: set[str] | None = None) -> ContextBundle:
        """Retrieve, rerank, promote parents, dedupe, and render context."""
        bundle = ContextBundle()
        bundle.query = query
        hits = self.search(query, k)
        hits = self.rerank(query, hits, refs or [])
        exclude_ids = exclude_ids or set()

        selected: dict[str, tuple[Chunk, float]] = {}
        by_id = {c.id: c for c, _ in hits}
        hit_scores = {c.id: s for c, s in hits}
        for chunk, score in hits:
            if chunk.id in exclude_ids:
                continue
            selected.setdefault(chunk.id, (chunk, score))
            # Promote the parent (whole section) for narrative grounding.
            if chunk.parent_id and chunk.parent_id in by_id:
                parent = by_id[chunk.parent_id]
                selected.setdefault(parent.id, (parent, hit_scores.get(parent.id, 0.0)))
            elif chunk.parent_id:
                parent = self._fetch(chunk.parent_id)
                if parent is not None:
                    selected.setdefault(parent.id, (parent, 0.0))

        ordered = sorted(selected.values(), key=lambda t: t[1], reverse=True)
        bundle.chunks = [c for c, _ in ordered]
        bundle.text = self._render(bundle.chunks)
        return bundle

    def _fetch(self, chunk_id: str) -> Chunk | None:
        for chunk in self.store.all_chunks():
            if chunk.id == chunk_id:
                return chunk
        return None

    def _render(self, chunks: list[Chunk]) -> str:
        blocks: list[str] = []
        budget = self.cfg.retrieval.max_context_chars
        for chunk in chunks:
            header = chunk.label()
            if chunk.subtitle:
                header += f" - {chunk.subtitle}"
            body = chunk.text or chunk.match_text
            block = f"{header}\n{body}"
            if sum(len(b) for b in blocks) + len(block) > budget and blocks:
                break
            blocks.append(block)
        return "\n\n---\n\n".join(blocks)

    # -- agent-driven re-retrieval --------------------------------------------

    def rewrite_query(self, instruction_text: str, feedback: str) -> str:
        """Ask the LLM to rewrite the retrieval query from QA feedback."""
        system = (
            "You are a search query rewriter for a clinical report RAG system. "
            "task: rewrite_query\n"
            "Given an authoring instruction and reviewer feedback about missing "
            "or wrong content, write ONE new search query (a single line, no "
            'quotes) that would retrieve better source chunks. Reply with ONLY '
            'a JSON object {"query": "..."}.'
        )
        user = f"INSTRUCTION:\n{instruction_text}\n\nFEEDBACK:\n{feedback}"
        data = self.llm.complete_json(system, user, model="author")
        return str(data.get("query", instruction_text))[:500]
