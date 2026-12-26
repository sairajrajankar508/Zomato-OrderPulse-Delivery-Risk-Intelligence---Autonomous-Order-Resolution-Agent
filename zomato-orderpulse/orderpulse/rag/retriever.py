"""Hybrid semantic + keyword retrieval."""

import asyncio
from collections.abc import Callable

import numpy as np

from orderpulse.core.decorators import ttl_cache
from orderpulse.core.types import PolicyChunk
from orderpulse.rag.embedder import Embedder
from orderpulse.rag.index import PolicyIndex

Reranker = Callable[[str, list[str]], list[float]]


class HybridRetriever:
    """``score = alpha * cosine + (1 - alpha) * normalised BM25``."""

    def __init__(
        self,
        index: PolicyIndex,
        embedder: Embedder,
        alpha: float = 0.7,
        reranker: Reranker | None = None,
    ) -> None:
        """Search ``index``; ``reranker`` optionally re-orders the top candidates."""
        self.index, self.embedder, self.alpha, self.reranker = index, embedder, alpha, reranker
        self.clauses = {c.clause_id: c for c in index.clauses}
        self._cached = ttl_cache(ttl_seconds=300)(self._search_async)

    def search_sync(
        self, query: str, k: int = 5, filters: dict[str, str] | None = None
    ) -> list[PolicyChunk]:
        """Blocking search. ``filters`` supports the ``section`` key."""
        scores = np.zeros(len(self.index.clauses))
        if self.alpha > 0:
            scores += self.alpha * self.index.cosine(self.embedder.encode([query])[0])
        if self.alpha < 1:
            scores += (1 - self.alpha) * self.index.keyword(query)
        section = (filters or {}).get("section")
        order = [
            int(i)
            for i in np.argsort(-scores, kind="stable")
            if section is None or self.index.clauses[i].section == section
        ]
        if self.reranker is not None:
            top = order[: max(k * 3, 10)]
            new = self.reranker(query, [self.index.clauses[i].text for i in top])
            order = [i for _, i in sorted(zip(new, top, strict=True), key=lambda p: -p[0])]
        return [
            PolicyChunk(
                clause_id=(c := self.index.clauses[i]).clause_id,
                section=c.section,
                text=c.text,
                max_credit_inr=c.max_credit_inr,
                score=round(float(scores[i]), 4),
            )
            for i in order[:k]
        ]

    async def _search_async(
        self, query: str, k: int, filters: dict[str, str] | None
    ) -> list[PolicyChunk]:
        return await asyncio.to_thread(self.search_sync, query, k, filters)

    async def search(
        self, query: str, k: int = 5, filters: dict[str, str] | None = None
    ) -> list[PolicyChunk]:
        """Cached asynchronous search."""
        return await self._cached(query, k, filters)


def cross_encoder_reranker(model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Reranker:
    """Optional cross-encoder re-ranker (downloads the model on first call)."""
    from sentence_transformers import CrossEncoder

    encoder = CrossEncoder(model, device="cpu")

    def rerank(query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in encoder.predict([(query, t) for t in texts])]

    return rerank
