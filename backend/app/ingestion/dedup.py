"""De-duplication for repeated FAQ items and templated Standards/Ops sections.

Preserves unique operational facts inside templated sections (e.g., contactless
card limit, EMI conversion rate, 2FA threshold, liquid fund redemption cap) by
collapsing duplicates into a single canonical chunk and storing every merged
section number and code in `aliases` + `duplicate_count`.
"""

from __future__ import annotations

import re

from app.schemas import Chunk

# Patterns normalized ONLY when computing deduplication signatures.
_FAQ_LEAD_RE = re.compile(r"^Q\d{1,3}\s*:\s*")
_FAQ_TRAIL_CASE_RE = re.compile(r"\([^)]*\b(?:case|query|inquiry)\s+\d+\)", re.I)
_BULLET_PREFIX_RE = re.compile(r"\b(?:Rule|Standard|Protocol|Guideline|Clause)\s+\d+\.\d+\b", re.I)
_SECTION_NUM_RE = re.compile(r"\bSection\s+\d+(?:\.\d+)*\b", re.I)
_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b")
_LEVEL_OR_NODE_RE = re.compile(r"\b(Risk Level|node)\s+\d+\b", re.I)


def faq_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for an FAQ chunk ignoring IDs and rotating codes."""
    t = _FAQ_LEAD_RE.sub("", chunk.text.strip())
    t = _FAQ_TRAIL_CASE_RE.sub("", t)
    t = _CODE_RE.sub("<CODE>", t)
    t = _LEVEL_OR_NODE_RE.sub(r"\1 <N>", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return f"faq::{chunk.document}::{t}"


def ops_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for repeated ops/standards prose chunks."""
    t = _BULLET_PREFIX_RE.sub("ITEM <N>", chunk.text.strip())
    t = _SECTION_NUM_RE.sub("Section <N>", t)
    t = _CODE_RE.sub("<CODE>", t)
    t = re.sub(r"\bStandards?\s+\d+\b", "Standard <N>", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return f"ops::{chunk.document}::{t}"


def table_row_signature(chunk: Chunk) -> str:
    """Compute a normalized signature for repeated ops tables (schema + non-ID cell values)."""
    if not chunk.table_headers:
        return f"table::{chunk.chunk_id}"
    # Normalize each row by replacing generated ID codes (e.g. SAV-OPS-401 -> <CODE>).
    rows_norm: list[str] = []
    for ln in chunk.text.splitlines():
        n = _CODE_RE.sub("<CODE>", ln.strip())
        n = re.sub(r"\s+", " ", n).lower()
        rows_norm.append(n)
    sig = "|".join(rows_norm)
    return f"table::{chunk.document}::{','.join(h.lower().strip() for h in chunk.table_headers)}::{sig}"


def deduplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Collapse duplicate FAQ, ops/standards, and identical-content repeated tables.

    Preserves the first occurrence as canonical (keeping its real body section
    metadata) and records all merged section numbers / FAQ IDs / clause codes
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
            # Ensure initial aliases contain own codes if any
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
            # Track malformed values union as well (never lose a warning)
            merged_malformed = list(canon.malformed_values)
            for mv in ch.malformed_values:
                if mv not in merged_malformed:
                    merged_malformed.append(mv)
            deduped[idx] = canon.model_copy(
                update={
                    "aliases": new_aliases,
                    "duplicate_count": canon.duplicate_count + 1,
                    "malformed_values": merged_malformed,
                }
            )

    return deduped
