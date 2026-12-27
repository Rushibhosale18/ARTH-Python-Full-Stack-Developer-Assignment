"""Unit tests for structure-aware chunking, token limit, and naive baseline."""

from __future__ import annotations

from app.config import settings
from app.ingestion.chunker import build_baseline_chunks, chunk_blocks
from app.ingestion.dedup import deduplicate_chunks
from app.ingestion.pdf_parser import parse_pdf


def test_all_structured_chunks_within_512_tokens_and_prefixed() -> None:
    for pdf in sorted(settings.data_dir.glob("sample_*.pdf")):
        _, blocks = parse_pdf(pdf)
        chunks = deduplicate_chunks(chunk_blocks(blocks))
        for ch in chunks:
            assert ch.token_count <= settings.max_chunk_tokens, (
                f"{ch.chunk_id} exceeded 512 tokens: {ch.token_count}"
            )
            expected_prefix = f"{ch.document_title} > Section {ch.section_number}:"
            assert ch.embed_text.startswith(expected_prefix), (
                f"{ch.chunk_id} missing embed prefix: {ch.embed_text[:80]}"
            )


def test_loan_foreclosure_chunk_reports_section_6_2_not_4_2() -> None:
    _, blocks = parse_pdf(settings.data_dir / "sample_5.pdf")
    chunks = deduplicate_chunks(chunk_blocks(blocks))
    fc = [
        c
        for c in chunks
        if c.block_type == "policy" and "foreclosure charge is 3%" in c.text
    ]
    assert len(fc) == 1
    assert fc[0].section_number == "6.2"
    assert "1.5%" in fc[0].text
    assert "initial 6 months" in fc[0].text


def test_baseline_chunker_fixed_700_chars_with_100_overlap() -> None:
    pdf = settings.data_dir / "sample_1.pdf"
    doc_meta, _ = parse_pdf(pdf)
    base = build_baseline_chunks(pdf, doc_meta, chunk_chars=700, overlap=100)
    assert len(base) > 50
    for ch in base:
        assert ch.strategy == "baseline"
        assert len(ch.text) <= 700
    # Consecutive windows overlap cleanly on interior text.
    assert base[0].text[-80:] in base[1].text
