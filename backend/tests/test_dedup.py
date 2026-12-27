"""Unit tests for FAQ/Ops deduplication, explicit code patterns, and fact preservation."""

from __future__ import annotations

import re

from app.ingestion.dedup import deduplicate_chunks
from app.schemas import Chunk

_FACT_VALUE_RE = re.compile(
    r"(?:₹\s*\d[\d,]*(?:\.\d+)?(?:\s*L|\s*lakh|\s*Lakhs?)?"
    r"|\b\d+(?:\.\d+)?%"
    r"|\bT\s*\+\s*\d+\b"
    r"|\b\d+\s*(?:days?|months?|years?|hrs?|hours?|outbound\s+transactions?)\b)",
    re.IGNORECASE,
)

_NON_CODE_TERMS = {
    "AES-256",
    "SHA-256",
    "PCI-DSS",
    "MMTC-PAMP",
    "FIN-BASE",
    "PL-MICRO",
    "PL-CORE",
    "PL-PRIME",
    "PL-EXECUTIVE",
}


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


def _extract_fact_values(text: str) -> set[str]:
    vals: set[str] = set()
    for m in _FACT_VALUE_RE.finditer(text):
        v = re.sub(r"\s+", " ", m.group(0).strip()).lower()
        vals.add(v)
    return vals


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
    assert "AES-256" not in out[0].aliases
    assert "Section 8" in out[0].aliases
    assert "Section 20" in out[0].aliases
    assert "FB-SEC-STD-020" in out[0].aliases


def test_no_product_or_security_standard_treated_as_code_or_alias(
    post_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    for name, chunks in post_dedup_chunks.items():
        for ch in chunks:
            bad_codes = set(ch.clause_codes) & _NON_CODE_TERMS
            bad_aliases = set(ch.aliases) & _NON_CODE_TERMS
            assert not bad_codes, f"{name}/{ch.chunk_id} misclassified codes: {bad_codes}"
            assert not bad_aliases, f"{name}/{ch.chunk_id} misclassified aliases: {bad_aliases}"


def test_real_corpus_has_exactly_ten_distinct_faqs_per_pdf(
    post_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    for name, chunks in post_dedup_chunks.items():
        faqs = [c for c in chunks if c.block_type == "faq"]
        assert len(faqs) == 10, f"{name} expected 10 FAQs, got {len(faqs)}"
        assert sum(c.duplicate_count for c in faqs) == 100


def test_dedup_preserves_all_distinct_fact_values_per_document(
    pre_dedup_chunks: dict[str, list[Chunk]],
    post_dedup_chunks: dict[str, list[Chunk]],
) -> None:
    lost_report: dict[str, list[str]] = {}
    for name, pre in pre_dedup_chunks.items():
        post = post_dedup_chunks[name]
        pre_facts: set[str] = set()
        for c in pre:
            pre_facts |= _extract_fact_values(c.text)
        post_facts: set[str] = set()
        for c in post:
            post_facts |= _extract_fact_values(c.text)
        missing = sorted(pre_facts - post_facts)
        if missing:
            lost_report[name] = missing
    assert not lost_report, f"Fact values lost during deduplication: {lost_report}"
