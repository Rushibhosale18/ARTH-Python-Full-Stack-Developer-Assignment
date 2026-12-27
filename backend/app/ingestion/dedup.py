"""De-duplication for repeated FAQ items and templated Standards/Ops sections.

Preserves unique operational facts inside templated sections (e.g., contactless
card limit, EMI conversion rate, 2FA threshold, liquid fund redemption cap) by
collapsing duplicates into a single canonical chunk and storing every merged
section number and explicit generated code in `aliases` + `duplicate_count`.
"""

from __future__ import annotations

import re

from app.ingestion.pdf_parser import REAL_CODE_RE
from app.schemas import Chunk

# Patterns normalized ONLY when computing deduplication signatures.
_FAQ_LEAD_RE = re.compile(r"^Q\d{1,3}\s*:\s*")
_FAQ_TRAIL_CASE_RE = re.compile(r"\([^)]*\b(?:case|query|inquiry)\s+\d+\)", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(
    r"\b(?:Rule|Standard|Protocol|Guideline|Clause)\s+\d+\.\d+\b",
    re.IGNORECASE,
)
_SECTION_NUM_RE = re.compile(r"\bSection\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
_LEVEL_OR_NODE_RE = re.compile(r"\b(Risk Level|node)\s+\d+\b", re.IGNORECASE)


def faq_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for an FAQ chunk ignoring IDs and rotating codes."""
    t = _FAQ_LEAD_RE.sub("", chunk.text.strip())
    t = _FAQ_TRAIL_CASE_RE.sub("", t)
    t = REAL_CODE_RE.sub("<CODE>", t)
    t = _LEVEL_OR_NODE_RE.sub(r"\1 <N>", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return f"faq::{chunk.document}::{t}"


def ops_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for repeated ops/standards prose chunks."""
    t = _BULLET_PREFIX_RE.sub("ITEM <N>", chunk.text.strip())
    t = _SECTION_NUM_RE.sub("Section <N>", t)
    t = REAL_CODE_RE.sub("<CODE>", t)
    t = re.sub(r"\bStandards?\s+\d+\b", "Standard <N>", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return f"ops::{chunk.document}::{t}"


def table_row_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for repeated ops tables (schema + non-ID cell values)."""
    if not chunk.table_headers:
        return f"table::{chunk.chunk_id}"
    rows_norm: list[str] = []
    for ln in chunk.text.splitlines():
        s = ln.strip()
        if s.startswith("[Table continued from previous page"):
            continue
        n = REAL_CODE_RE.sub("<CODE>", s)
        n = re.sub(r"\s+", " ", n).lower()
        rows_norm.append(n)
    sig = "|".join(rows_norm)
    hdr_sig = ",".join(h.lower().strip() for h in chunk.table_headers)
    return f"table::{chunk.document}::{hdr_sig}::{sig}"


def deduplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Collapse duplicate FAQ, ops/standards, and identical-content repeated tables.

    Preserves the first occurrence as canonical (keeping its real body section
    metadata) and records all merged section numbers / FAQ IDs / generated codes
    in `aliases` and `duplicate_count`.
    """
    deduped: list[Chunk] = []
    seen_index: dict[str, int] = {}

    for ch in chunks:
        if ch.block_type == "faq":
            sig = faq_signature(ch)
        elif ch.block_type == "ops":
            sig = ops_signature(ch)
        elif ch.block_type == "table":
            sig = table_row_signature(ch)
        else:
            # Policy sections are never collapsed blindly.
            deduped.append(ch)
            continue

        if sig not in seen_index:
            seen_index[sig] = len(deduped)
            if not ch.aliases:
                ch = ch.model_copy(update={"aliases": list(ch.clause_codes)})
            deduped.append(ch)
        else:
            idx = seen_index[sig]
            canon = deduped[idx]
            new_aliases = list(canon.aliases)
            sec_alias = f"Section {ch.section_number}"
            if ch.section_number != canon.section_number and sec_alias not in new_aliases:
                new_aliases.append(sec_alias)
            for code in ch.clause_codes:
                if code not in new_aliases:
                    new_aliases.append(code)
            if ch.block_type == "faq":
                m = re.match(r"^(Q\d{1,3})\s*:", ch.text.strip())
                if m and m.group(1) not in new_aliases:
                    new_aliases.append(m.group(1))
            merged_malformed = list(dict.fromkeys(canon.malformed_values + ch.malformed_values))
            deduped[idx] = canon.model_copy(
                update={
                    "aliases": new_aliases,
                    "duplicate_count": canon.duplicate_count + 1,
                    "malformed_values": merged_malformed,
                }
            )

    return deduped
