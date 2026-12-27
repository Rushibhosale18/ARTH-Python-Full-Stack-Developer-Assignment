"""Optional ONNX cross-encoder reranker via fastembed (no torch dependency)."""

from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import settings
from app.retrieval.hybrid import RetrievedChunk


class CrossEncoderReranker:
    """Lightweight cross-encoder wrapper behind settings.rerank_enabled."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.rerank_model
        self.model = TextCrossEncoder(model_name=self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score (query, passage) pairs jointly and return top_k sorted descending."""
        if not candidates:
            return []
        docs = [c.chunk.embed_text for c in candidates]
        scores = list(self.model.rerank(query, docs))
        out: list[RetrievedChunk] = []
        for rc, s in zip(candidates, scores, strict=True):
            fs = float(s)
            out.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=fs,
                    dense_score=rc.dense_score,
                    bm25_score=rc.bm25_score,
                    rrf_score=rc.rrf_score,
                    rerank_score=fs,
                )
            )
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:top_k]
