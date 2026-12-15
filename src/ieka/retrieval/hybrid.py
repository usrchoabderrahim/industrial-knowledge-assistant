"""Hybrid search: keywords and meaning, fused by rank.

BM25 finds the passages that use the words of the question; the vector search finds the ones
that mean the same thing in other words. Each fails where the other works, so both run and
their rankings are merged with Reciprocal Rank Fusion.
"""

from collections.abc import Sequence

from ieka.contracts import Chunk, Embedder, SearchHit, VectorStore
from ieka.retrieval.bm25 import Bm25Index

RRF_K = 60
"""The constant of the original paper (Cormack et al., 2009). It softens the gap between rank 1
and rank 2: a larger k makes the first places count less, so one list cannot decide alone."""
POOL = 50
"""How many results each search contributes before fusion."""


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Each ranking is a list of ids, best first. An id scores 1 / (k + rank) in every list it
    appears in, rank starting at 1, and the scores add up. Only the order inside a list matters,
    never its scores: BM25 scores (about 10) and cosine scores (about 0.8) cannot be compared,
    which is why they are not averaged. Ties go to the smaller id.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, identifier in enumerate(ranking, 1):
            scores[identifier] = scores.get(identifier, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridSearch:
    def __init__(self, bm25: Bm25Index, vectors: VectorStore, embedder: Embedder) -> None:
        self.bm25 = bm25
        self.vectors = vectors
        self.embedder = embedder

    def vector(self, query: str, k: int = 10) -> list[SearchHit]:
        return self.vectors.search(self.embedder.embed_query(query), k)

    def hybrid(self, query: str, k: int = 10, pool: int = POOL) -> list[SearchHit]:
        by_keywords = self.bm25.search(query, max(pool, k))
        by_meaning = self.vector(query, max(pool, k))
        chunks: dict[str, Chunk] = {hit.chunk.id: hit.chunk for hit in by_keywords + by_meaning}
        fused = reciprocal_rank_fusion(
            [[hit.chunk.id for hit in by_keywords], [hit.chunk.id for hit in by_meaning]]
        )
        return [SearchHit(chunks[identifier], score) for identifier, score in fused[:k]]
