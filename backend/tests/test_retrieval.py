"""Unit tests for BM25 tokenization, RRF fusion, diversity filter, soft boost, and gate."""

from __future__ import annotations

from app.retrieval.gate import calibrate_threshold_curve, check_relevance_gate
from app.retrieval.hybrid import (
    RetrievedChunk,
    apply_diversity_filter,
    apply_soft_category_boost,
    reciprocal_rank_fusion,
    two_pool_search,
)
from app.retrieval.indexer import tokenize_bm25
from app.schemas import Chunk


def _chunk(cid: str, text: str, category: str = "personal_loans") -> Chunk:
    return Chunk(
        chunk_id=cid,
        document="sample_5.pdf",
        document_title="Loans",
        category=category,
        section_number="6.2",
        section_title="Foreclosure",
        block_type="policy",
        page_start=3,
        page_end=3,
        text=text,
        embed_text=text,
        token_count=20,
    )


def test_bm25_tokenizer_preserves_amounts_percent_and_t_plus() -> None:
    toks = tokenize_bm25("Foreclosure 3% + 18% GST, min ₹1,000, reversal T+2 days")
    assert "3%" in toks
    assert "18%" in toks
    assert "₹1000" in toks
    assert "1000" in toks
    assert "t+2" in toks


def test_reciprocal_rank_fusion_promotes_shared_hit() -> None:
    c1 = _chunk("c1", "unique dense hit")
    c2 = _chunk("c2", "shared hit in both lists")
    c3 = _chunk("c3", "unique bm25 hit")
    dense = [RetrievedChunk(c1, 0.9, dense_score=0.9), RetrievedChunk(c2, 0.8, dense_score=0.8)]
    bm25 = [RetrievedChunk(c3, 9.0, bm25_score=9.0), RetrievedChunk(c2, 8.0, bm25_score=8.0)]
    fused = reciprocal_rank_fusion(dense, bm25, k_rrf=60)
    assert fused[0].chunk.chunk_id == "c2"
    assert fused[0].dense_score == 0.8
    assert fused[0].bm25_score == 8.0


def test_diversity_filter_drops_near_duplicate() -> None:
    a = _chunk("a", "the applicable foreclosure charge is 3 percent of outstanding principal")
    b = _chunk("b", "the applicable foreclosure charge is 3 percent of outstanding principal")
    c = _chunk("c", "minimum deposit is 1000 rupees for fixed deposit account")
    res = [RetrievedChunk(a, 0.9), RetrievedChunk(b, 0.89), RetrievedChunk(c, 0.7)]
    out = apply_diversity_filter(res, top_k=2, max_jaccard=0.85)
    assert [r.chunk.chunk_id for r in out] == ["a", "c"]


def test_soft_category_boost_reorders_without_dropping() -> None:
    a = _chunk("a", "text a", category="fixed_deposits")
    b = _chunk("b", "text b", category="personal_loans")
    res = [RetrievedChunk(a, 0.50), RetrievedChunk(b, 0.48)]
    out = apply_soft_category_boost(res, "personal_loans", boost_factor=1.15)
    assert [r.chunk.chunk_id for r in out] == ["b", "a"]


def test_relevance_gate_and_calibration() -> None:
    c = _chunk("c", "test")
    assert check_relevance_gate([RetrievedChunk(c, 0.70, dense_score=0.70)], threshold=0.60).passed
    assert not check_relevance_gate([RetrievedChunk(c, 0.52, dense_score=0.52)], threshold=0.60).passed
    curve, thr = calibrate_threshold_curve([0.72, 0.68, 0.80], [0.40, 0.48])
    assert 0.48 <= thr <= 0.68
    assert len(curve) > 5


def test_two_pool_search_never_lets_faq_crowd_out_policy(monkeypatch) -> None:
    import app.retrieval.hybrid as hyb

    p_chunks = [_chunk(f"p{i}", f"policy {i}") for i in range(4)]
    f_chunks = [
        _chunk(f"f{i}", f"faq {i}").model_copy(update={"block_type": "faq", "section_number": "23"})
        for i in range(4)
    ]

    class FakeIdx:
        def __init__(self, name: str, items: list[Chunk]) -> None:
            self.name = name
            self.items = items

    def fake_dense(idx, query: str, top_n: int = 20, **kwargs):
        score = 0.99 if idx.name == "faq" else 0.70
        return [RetrievedChunk(c, score, dense_score=score) for c in idx.items[:top_n]]

    def fake_bm25(idx, query: str, top_n: int = 20):
        return [RetrievedChunk(c, 10.0, bm25_score=10.0) for c in idx.items[:top_n]]

    monkeypatch.setattr(hyb, "dense_search", fake_dense)
    monkeypatch.setattr(hyb, "bm25_search", fake_bm25)

    p_hits, f_hits, max_sim = two_pool_search(
        FakeIdx("policy", p_chunks),  # type: ignore[arg-type]
        FakeIdx("faq", f_chunks),  # type: ignore[arg-type]
        "any query",
        k_policy=3,
        k_faq=2,
        mode="hybrid",
    )
    assert len(p_hits) == 3
    assert len(f_hits) == 2
    assert all(r.chunk.block_type == "policy" for r in p_hits)
    assert all(r.chunk.block_type == "faq" for r in f_hits)
    assert max_sim == 0.99
