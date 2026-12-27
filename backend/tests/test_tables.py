"""Unit tests for font-aware table extraction and merged cross-page tables."""

from __future__ import annotations

from app.schemas import Chunk


def test_fd_rate_table_keeps_tenure_and_both_rates_together(
    pre_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    chunks = pre_dedup_chunks["sample_1.pdf"]
    fd_tables = [c for c in chunks if c.section_number == "1" and c.block_type == "table"]
    assert len(fd_tables) == 1
    txt = fd_tables[0].text
    row_1yr = next(ln for ln in txt.splitlines() if "1 year to less than 2 years" in ln)
    assert "7.50% p.a." in row_1yr
    assert "8.00% p.a." in row_1yr
    assert "Quarterly Compounded" in row_1yr


def test_savings_slab_table_restores_rupee_and_shorthand(
    pre_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    chunks = pre_dedup_chunks["sample_4.pdf"]
    slab = next(c for c in chunks if c.section_number == "2" and c.block_type == "table")
    assert "₹1,00,000" in slab.text
    assert "₹10,00,000" in slab.text
    assert "Incremental balance above ₹1L" in slab.text
    assert "Incremental balance above ₹10L" in slab.text
    assert "I1L" not in slab.text and "I1,00,000" not in slab.text


def test_page_split_table_merged_into_one_chunk_sample_4_sec_21(
    post_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    chunks = post_dedup_chunks["sample_4.pdf"]
    sec21_tables = [c for c in chunks if c.section_number == "21" and c.block_type == "table"]
    assert len(sec21_tables) == 1, f"Expected 1 merged chunk, got {len(sec21_tables)}"
    c = sec21_tables[0]
    assert c.page_start == 8
    assert c.page_end == 9
    assert c.table_headers == ["Banking Service", "Standard Charge", "Notes"]
    # Rows from both page 8 and page 9 live together in one logical chunk.
    assert "Physical Debit Card Annual Fee" in c.text
    assert "Banking Service: UPI & IMPS Outward Transfers" in c.text
    assert "Standard Charge: ₹0 (Free)" in c.text
    assert "Account Closure Fee (15 days to 12 months)" in c.text
