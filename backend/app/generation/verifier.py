"""Server-side citation builder and deterministic number verifier.

Ensures:
1. LLM output parses cleanly into {status, answer, citations}.
2. Every cited chunk_id actually came from the retrieved pool (hallucinated IDs rejected).
3. Citations are constructed strictly from server chunk metadata (never LLM text).
4. Every number/currency/% in the answer exists in a cited chunk OR the user's question
   (normalizing ₹, commas, lakh/L, %, T+N). Unsupported arithmetic is REJECTED.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

from app.retrieval.hybrid import RetrievedChunk
from app.schemas import ChatStatus, Chunk, Citation

ALLOWED_STATUSES: set[str] = {"answered", "not_offered", "not_found", "conflict", "clarify"}

# Matches currency/lakh/percent/T+N/plain numbers (excluding identifiers like U69, 15G, 15H, 2FA, AES-256).
_NUMBER_RE = re.compile(
    r"(?:₹\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|lacs?|l)\b)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:lakhs?|lacs?)\b"
    r"|\b\d[\d,]*(?:\.\d+)?\s*%"
    r"|\bT\s*\+\s*\d+\b"
    r"|(?<![A-Za-z0-9-])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9-]))",
    re.IGNORECASE,
)

# Section refs in answer text like "Section 6.2", "Section 21"
_SECTION_REF_RE = re.compile(r"\bSection\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(r"\b[A-Z0-9]+-[A-Z0-9-]+\b|\b(?:U\d{2}|15G|15H|2FA|24K|26AS|194A|123Pay|ISO|SOC|PCI|TLS|AES|HTTP)\b", re.IGNORECASE)


def parse_llm_json(raw_text: str) -> tuple[ChatStatus, str, list[str]]:
    """Parse strict JSON (tolerating accidental markdown code fences) into typed fields."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    data = json.loads(txt)
    if not isinstance(data, dict):
        raise TypeError("Model output must be a JSON object")

    status = str(data.get("status", "")).strip()
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status: {status!r}")

    answer = str(data.get("answer", "")).strip()
    if not answer:
        raise ValueError("Empty answer field")

    citations = data.get("citations", [])
    if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
        raise ValueError("citations must be a list of chunk_id strings")

    return status, answer, citations  # type: ignore[return-value]


def validate_and_build_citations(
    cited_ids: list[str],
    retrieved_by_id: dict[str, RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Reject chunk IDs not in the retrieved pool and build Citation objects from metadata."""
    valid: list[Citation] = []
    rejected: list[str] = []
    seen: set[str] = set()

    for cid in cited_ids:
        cid_clean = cid.strip()
        if cid_clean in seen:
            continue
        seen.add(cid_clean)
        rc = retrieved_by_id.get(cid_clean)
        if rc is None:
            rejected.append(cid_clean)
            continue
        c = rc.chunk
        rel = rc.dense_score if rc.dense_score is not None else None
        valid.append(
            Citation(
                chunk_id=c.chunk_id,
                document=c.document,
                document_title=c.document_title,
                section_number=c.section_number,
                section_title=c.section_title,
                block_type=c.block_type,
                page_start=c.page_start,
                page_end=c.page_end,
                text=c.text,
                malformed_values=list(c.malformed_values),
                retrieval_relevance=round(rel, 4) if rel is not None else None,
            )
        )
    return valid, rejected


def _fmt_decimal(d: Decimal) -> str:
    """Format Decimal without trailing fractional zeros (e.g. 3.00 -> '3', 1.50 -> '1.5')."""
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def normalize_number_token(raw: str) -> str:
    """Normalize ₹, commas, lakh/L, %, and T+N into a canonical comparable key."""
    s = raw.strip().lower()
    # T + 2 -> t+2
    m_t = re.match(r"^t\s*\+\s*(\d+)$", s)
    if m_t:
        return f"t+{m_t.group(1)}"

    # Keep malformed Indian-comma tokens (e.g. ₹1,00,0 or ₹5,00,0) LITERAL so they never collide with ₹1,000 / ₹5,000!
    m_mal = re.match(r"^₹?\s*(\d{1,3}(?:,\d{1,3})+)$", s)
    if m_mal:
        groups = m_mal.group(1).split(",")
        if len(groups[-1]) != 3 or any(len(g) not in (2, 3) for g in groups[1:-1]):
            return f"malformed:{m_mal.group(1)}"

    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()

    s = s.lstrip("₹").replace(",", "").strip()

    mult = Decimal(1)
    m_lakh = re.match(r"^(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)$", s)
    if m_lakh:
        s = m_lakh.group(1)
        mult = Decimal(100000)

    try:
        val = Decimal(s) * mult
    except InvalidOperation:
        return raw.strip().lower()

    canon = _fmt_decimal(val)
    return f"{canon}%" if is_pct else canon


def extract_canonical_numbers(text: str) -> list[tuple[str, str]]:
    """Extract (raw, canonical) numeric tokens, skipping code identifiers & section refs."""
    # Mask out code identifiers like FB-SEC-STD-007, 1800-346-2273 (Wait: keep phone digits? mask codes)
    masked = _CODE_SPAN_RE.sub(" ", text)
    # Mask out explicit section references ("Section 6.2", "Section 21")
    masked = _SECTION_REF_RE.sub(" ", masked)
    # Mask out email addresses & dates? Dates like 31 or 30 match chunk text verbatim anyway.
    # Mask "24/7" or "T+2" handled by regex cleanly.
    out: list[tuple[str, str]] = []
    for m in _NUMBER_RE.finditer(masked):
        raw = m.group(0).strip()
        if not raw:
            continue
        out.append((raw, normalize_number_token(raw)))
    return out


def verify_numbers_in_answer(
    answer: str,
    cited_chunks: list[Chunk],
    user_query: str,
    rewritten_query: str = "",
) -> list[str]:
    """Verify every numeric figure in `answer` occurs in a cited chunk OR the user's question.

    Returns a list of error strings (empty list means PASSED). Rejects unsupported
    arithmetic such as computed interest payouts or computed fee amounts.
    """
    allowed: set[str] = set()
    # Numbers from cited chunks (authoritative evidence)
    for c in cited_chunks:
        for _, canon in extract_canonical_numbers(c.text):
            allowed.add(canon)
            # Also allow matching bare numeric value of a % if cited text says "18%" (or vice versa stays strict!).
        # Allow citing chunk's own section number or malformed tokens verbatim
        allowed.add(c.section_number.lower())
        for mv in c.malformed_values:
            allowed.add(normalize_number_token(mv))
            allowed.add(mv.lower())

    # Numbers explicitly supplied by the user's question (e.g. ₹5,00,000, ₹7,000, 18 months)
    for src_q in (user_query, rewritten_query):
        if src_q:
            for _, canon in extract_canonical_numbers(src_q):
                allowed.add(canon)

    # Also allow trivial structural ordinal words/numbers like "Tier 1/2/3", "Level 1/2/3" when present
    # in chunk text — already covered above by chunk extraction.
    unsupported: list[str] = []
    for raw, canon in extract_canonical_numbers(answer):
        if canon in allowed:
            continue
        # Tolerate "1.5" vs "1.5%" ONLY if exact % exists? No — keep % strict against raw unit confusion,
        # except tolerate "₹100" vs "100" (already normalized to "100"!).
        # Check if raw appears literally in any cited chunk or question (for phone numbers etc.)
        if any(raw.lower() in txt.lower() for txt in ([c.text for c in cited_chunks] + [user_query])):
            continue
        if raw not in unsupported:
            unsupported.append(raw)

    if unsupported:
        return [f"Unsupported numbers not found in cited chunks or user question: {', '.join(unsupported)}"]
    return []
