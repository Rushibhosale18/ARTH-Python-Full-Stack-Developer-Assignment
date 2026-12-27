"""Dense search, BM25 search, Reciprocal Rank Fusion (RRF), soft boost, and diversity."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import settings
from app.retrieval.indexer import RetrievalIndex, tokenize_bm25
from app.schemas import Chunk

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with raw dense similarity, fused score, and stage scores."""

    chunk: Chunk
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


def dense_search(
    index: RetrievalIndex,
    query: str,
    top_n: int = 20,
    *,
    use_bge_prefix: bool = True,
) -> list[RetrievedChunk]:
    """Run cosine vector search in ChromaDB and return similarity in [0, 1]."""
    q_text = f"{settings.bge_query_prefix}{query}" if use_bge_prefix else query
    q_vec = next(index.embedder.embed([q_text])).tolist()
    n = min(top_n, len(index.chunks))
    res = index.collection.query(query_embeddings=[q_vec], n_results=n, include=["distances"])
    ids = res["ids"][0]
    dists = res["distances"][0]
    out: list[RetrievedChunk] = []
    for cid, dist in zip(ids, dists, strict=True):
        # ChromaDB cosine distance = 1 - cosine_similarity
        sim = float(1.0 - dist)
        out.append(RetrievedChunk(chunk=index.chunks_by_id[cid], score=sim, dense_score=sim))
    return out


def bm25_search(index: RetrievalIndex, query: str, top_n: int = 20) -> list[RetrievedChunk]:
    """Run lexical BM25Okapi search."""
    q_tokens = tokenize_bm25(query)
    if not q_tokens:
        return []
    scores = index.bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_n]
    out: list[RetrievedChunk] = []
    for i in ranked_idx:
        s = float(scores[i])
        if s <= 0.0:
            continue
        out.append(RetrievedChunk(chunk=index.chunks[i], score=s, bm25_score=s))
    return out


def reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    k_rrf: int | None = None,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF)."""
    k = k_rrf if k_rrf is not None else settings.rrf_k
    by_id: dict[str, RetrievedChunk] = {}

    for rank, rc in enumerate(dense_hits, start=1):
        cid = rc.chunk.chunk_id
        contrib = dense_weight / (k + rank)
        by_id[cid] = RetrievedChunk(
            chunk=rc.chunk,
            score=contrib,
            dense_score=rc.dense_score,
            bm25_score=None,
            rrf_score=contrib,
        )

    for rank, rc in enumerate(bm25_hits, start=1):
        cid = rc.chunk.chunk_id
        contrib = bm25_weight / (k + rank)
        if cid in by_id:
            prev = by_id[cid]
            new_rrf = (prev.rrf_score or 0.0) + contrib
            by_id[cid] = RetrievedChunk(
                chunk=prev.chunk,
                score=new_rrf,
                dense_score=prev.dense_score,
                bm25_score=rc.bm25_score,
                rrf_score=new_rrf,
            )
        else:
            by_id[cid] = RetrievedChunk(
                chunk=rc.chunk,
                score=contrib,
                dense_score=None,
                bm25_score=rc.bm25_score,
                rrf_score=contrib,
            )

    fused = sorted(by_id.values(), key=lambda r: r.score, reverse=True)
    return fused


def apply_soft_category_boost(
    results: list[RetrievedChunk],
    preferred_category: str | None,
    boost_factor: float = 1.15,
) -> list[RetrievedChunk]:
    """Apply a gentle multiplicative score boost for a likely category (never hard-filters)."""
    if not preferred_category:
        return results
    boosted: list[RetrievedChunk] = []
    for rc in results:
        mult = boost_factor if rc.chunk.category == preferred_category else 1.0
        boosted.append(
            RetrievedChunk(
                chunk=rc.chunk,
                score=rc.score * mult,
                dense_score=rc.dense_score,
                bm25_score=rc.bm25_score,
                rrf_score=rc.rrf_score,
                rerank_score=rc.rerank_score,
            )
        )
    boosted.sort(key=lambda r: r.score, reverse=True)
    return boosted


def _jaccard_tokens(a: str, b: str) -> float:
    sa = set(_WORD_RE.findall(a.lower()))
    sb = set(_WORD_RE.findall(b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def apply_diversity_filter(
    results: list[RetrievedChunk],
    top_k: int,
    max_jaccard: float = 0.85,
) -> list[RetrievedChunk]:
    """Drop near-duplicate passages so top-k stays informative."""
    kept: list[RetrievedChunk] = []
    for rc in results:
        if all(_jaccard_tokens(rc.chunk.text, k.chunk.text) < max_jaccard for k in kept):
            kept.append(rc)
        if len(kept) >= top_k:
            break
    return kept
