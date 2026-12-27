"""Unit tests for FAQ and Standards/Ops deduplication with alias preservation."""

from __future__ import annotations

from app.config import settings
from app.ingestion.chunker import chunk_blocks
from app.ingestion.dedup import deduplicate_chunks
from app.ingestion.pdf_parser import parse_pdf
from app.schemas import Chunk


def _make_faq_chunk(idx: int) -> Chunk:
    text = (
        f"Q{idx:03d}: What is the minimum deposit? (Wealth product query {idx})\n"
        f"Under Section 1, the minimum deposit is ₹1,000. [Clause WLTH-POL-{idx:03d}].\n"
        f"• Category code WLT-CAT-{idx % 4:02d}."
    )
    return Chunk(
        chunk_id=f"doc_s23_faq_{idx:03d}",
        document="doc.pdf",
        document_title="Doc",
        category="fixed_deposits",
        section_number="23",
        section_title="FAQ",
        block_type="faq",
        page_start=8,
        page_end=8,
        clause_codes=[f"WLTH-POL-{idx:03d}", f"WLT-CAT-{idx % 4:02d}"],
        text=text,
        embed_text=text,
        token_count=50,
    )


def _make_ops_chunk(sec_num: int) -> Chunk:
    text = (
        f"Standard FB-SEC-STD-{sec_num:03d} mandates AES-256.\n"
        f"• Standard {sec_num}.2: Two-Factor Authentication (2FA) above ₹2,000."
    )
    return Chunk(
        chunk_id=f"doc_s{sec_num}_ops_001",
        document="doc.pdf",
        document_title="Doc",
        category="kyc_security",
        section_number=str(sec_num),
        section_title=f"Standards {sec_num}",
        block_type="ops",
        page_start=3,
        page_end=3,
        clause_codes=[f"FB-SEC-STD-{sec_num:03d}"],
        text=text,
        embed_text=text,
        token_count=40,
    )


def test_faq_dedup_collapses_ten_copies_and_keeps_aliases() -> None:
    raw = [_make_faq_chunk(i) for i in range(1, 11)]
    out = deduplicate_chunks(raw)
    assert len(out) == 1
    assert out[0].duplicate_count == 10
    assert "Q010" in out[0].aliases
    assert "WLTH-POL-010" in out[0].aliases


def test_ops_dedup_collapses_standards_and_preserves_fact_and_aliases() -> None:
    raw = [_make_ops_chunk(n) for n in range(7, 21)]
    out = deduplicate_chunks(raw)
    assert len(out) == 1
    assert out[0].duplicate_count == 14
    assert "₹2,000" in out[0].text
    assert "Section 8" in out[0].aliases
    assert "Section 20" in out[0].aliases
    assert "FB-SEC-STD-020" in out[0].aliases


def test_real_corpus_has_exactly_ten_distinct_faqs_per_pdf() -> None:
    for pdf in sorted(settings.data_dir.glob("sample_*.pdf")):
        _, blocks = parse_pdf(pdf)
        chunks = deduplicate_chunks(chunk_blocks(blocks))
        faqs = [c for c in chunks if c.block_type == "faq"]
        assert len(faqs) == 10, f"{pdf.name} expected 10 FAQs, got {len(faqs)}"
        assert sum(c.duplicate_count for c in faqs) == 100
