"""Unit tests for font-aware rupee fixing, TOC stripping, markdown cleaning, and malformed values."""

from __future__ import annotations

from app.config import settings
from app.ingestion.chunker import chunk_blocks
from app.ingestion.dedup import deduplicate_chunks
from app.ingestion.pdf_parser import (
    find_malformed_currency,
    parse_pdf,
    spans_to_text,
    strip_leaked_markdown,
)


def test_spans_to_text_restores_rupee_from_zapfdingbats_font() -> None:
    spans = [
        {"font": "Helvetica", "text": "Minimum deposit of "},
        {"font": "ZapfDingbats", "text": "I"},
        {"font": "Helvetica", "text": "1,000 and slab above "},
        {"font": "ZapfDingbats", "text": "I"},
        {"font": "Helvetica", "text": "1L."},
    ]
    assert spans_to_text(spans) == "Minimum deposit of ₹1,000 and slab above ₹1L."


def test_spans_to_text_restores_pdfplumber_letter_n_when_zapfdingbats() -> None:
    spans = [
        {"font": "ZapfDingbats", "text": "n"},
        {"font": "Helvetica", "text": "1.5L/mo"},
    ]
    assert spans_to_text(spans) == "₹1.5L/mo"


def test_spans_to_text_leaves_real_letters_unchanged() -> None:
    spans = [
        {"font": "Helvetica", "text": "I100% agree Item I1 and node n2 belong to India."},
        {"font": "Helvetica-Bold", "text": "I will not change real I or n letters."},
    ]
    result = spans_to_text(spans)
    assert "₹" not in result
    assert result == "I100% agree Item I1 and node n2 belong to India.I will not change real I or n letters."


def test_strip_leaked_markdown() -> None:
    raw = "Extra **0.50% p.a.** email `support@finbase.com` and **zero interest**."
    assert strip_leaked_markdown(raw) == "Extra 0.50% p.a. email support@finbase.com and zero interest."


def test_find_malformed_currency_flags_without_repair() -> None:
    assert find_malformed_currency("Loan cancellation fee ₹1,00,0 + interest") == ["₹1,00,0"]
    assert find_malformed_currency("Contactless tap ₹5,00,0 daily") == ["₹5,00,0"]
    assert find_malformed_currency("Valid ₹1,000 and ₹1,00,000 and ₹1L and ₹50,00,000") == []


def test_no_chunk_uses_missing_toc_section_or_leaks_toc() -> None:
    missing_by_doc = {
        "sample_1.pdf": {"21"},
        "sample_2.pdf": {"22"},
        "sample_3.pdf": {"22"},
        "sample_4.pdf": {"22"},
        "sample_6.pdf": {"21", "22"},
    }
    for name, missing in missing_by_doc.items():
        doc_meta, blocks = parse_pdf(settings.data_dir / name)
        chunks = deduplicate_chunks(chunk_blocks(blocks))
        assert not (set(doc_meta.body_sections) & missing), f"{name} body_sections leaked missing TOC section"
        for ch in chunks:
            assert ch.section_number not in missing, f"{ch.chunk_id} used missing section {ch.section_number}"
            assert "](#section-" not in ch.text, f"{ch.chunk_id} leaked TOC markdown link"
            assert "**" not in ch.text and "`" not in ch.text, f"{ch.chunk_id} leaked markdown"


def test_malformed_source_values_preserved_verbatim() -> None:
    _, b4 = parse_pdf(settings.data_dir / "sample_4.pdf")
    c4 = deduplicate_chunks(chunk_blocks(b4))
    assert any("₹5,00,0" in c.text and "₹5,00,0" in c.malformed_values for c in c4)

    _, b5 = parse_pdf(settings.data_dir / "sample_5.pdf")
    c5 = deduplicate_chunks(chunk_blocks(b5))
    assert any("₹1,00,0" in c.text and "₹1,00,0" in c.malformed_values for c in c5)


def test_extended_protocol_annexures_separated_from_q100() -> None:
    _, b1 = parse_pdf(settings.data_dir / "sample_1.pdf")
    c1 = deduplicate_chunks(chunk_blocks(b1))
    assert any(c.section_number == "FDW-EXT-001" and c.block_type == "ops" for c in c1)
    assert all("FDW-EXT-001" not in c.text for c in c1 if c.block_type == "faq")

    _, b6 = parse_pdf(settings.data_dir / "sample_6.pdf")
    c6 = deduplicate_chunks(chunk_blocks(b6))
    ext6 = [c for c in c6 if c.section_number.startswith("KYC-EXT-")]
    assert len(ext6) == 1
    assert ext6[0].duplicate_count == 3
    assert all("KYC-EXT-" not in c.text for c in c6 if c.block_type == "faq")
