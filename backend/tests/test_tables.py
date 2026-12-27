"""Unit tests for font-aware table extraction and cross-page header carry-forward."""

from __future__ import annotations

from app.config import settings
from app.ingestion.chunker import chunk_blocks
from app.ingestion.pdf_parser import parse_pdf


def test_fd_rate_table_keeps_tenure_and_both_rates_together() -> None:
    _, blocks = parse_pdf(settings.data_dir / "sample_1.pdf")
    chunks = chunk_blocks(blocks)
    fd_tables = [c for c in chunks if c.section_number == "1" and c.block_type == "table"]
    assert len(fd_tables) == 1
    txt = fd_tables[0].text
    assert "Tenure Bucket: 1 year to less than 2 years" in txt
    row_1yr = next(ln for ln in txt.splitlines() if "1 year to less than 2 years" in ln)
    assert "7.50% p.a." in row_1yr
    assert "8.00% p.a." in row_1yr
    assert "Quarterly Compounded" in row_1yr


def test_savings_slab_table_restores_rupee_and_shorthand() -> None:
    _, blocks = parse_pdf(settings.data_dir / "sample_4.pdf")
    chunks = chunk_blocks(blocks)
    slab = next(c for c in chunks if c.section_number == "2" and c.block_type == "table")
    assert "₹1,00,000" in slab.text
    assert "₹10,00,000" in slab.text
    assert "Incremental balance above ₹1L" in slab.text
    assert "Incremental balance above ₹10L" in slab.text
    assert "I1L" not in slab.text and "I1,00,000" not in slab.text


def test_cross_page_table_header_carry_forward_sample_4_sec_21() -> None:
    _, blocks = parse_pdf(settings.data_dir / "sample_4.pdf")
    chunks = chunk_blocks(blocks)
    cont = [
        c
        for c in chunks
        if c.section_number == "21" and c.block_type == "table" and c.table_continued_from_prev_page
    ]
    assert len(cont) == 1
    c = cont[0]
    assert c.page_start == 9
    assert c.table_headers == ["Banking Service", "Standard Charge", "Notes"]
    assert "Banking Service: UPI & IMPS Outward Transfers" in c.text
    assert "Standard Charge: ₹0 (Free)" in c.text
    assert "Account Closure Fee (15 days to 12 months)" in c.text
