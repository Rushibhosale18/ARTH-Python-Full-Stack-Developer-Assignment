"""Query rewriter for Hinglish/Marathi/code-mixed text, typos, and multi-turn follow-ups.

Runs BEFORE retrieval and the relevance gate so non-English or typoed queries
do not fall below the gate threshold. Strictly rejects any rewrite that injects
new numbers absent from the user's question or conversation history.
"""

from __future__ import annotations

import logging
import re

from app.generation.llm_client import LLMClient, LLMError, RateLimitError
from app.generation.prompts import REWRITE_PROMPT

logger = logging.getLogger(__name__)

# General lexical markers for Hindi/Marathi transliterated queries (not question-specific).
_CODE_MIX_MARKERS = {
    "kya", "kitna", "kiti", "kaise", "karu", "karna", "karaycha", "aahe", "hai",
    "mera", "meri", "mere", "pe", "mein", "aur", "nahi", "kab", "milega",
    "lagta", "katta", "katega", "band", "todne", "gum", "hazar", "mahine",
    "mahinyat", "saal", "baad", "turant", "koi", "paise", "paisa", "baare",
}

_FOLLOW_UP_STARTS = (
    "and ", "what about", "how about", "also ", "then ", "if so", "after that",
)

_NUM_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _extract_raw_digits(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUM_TOKEN_RE.findall(text)}


def _has_non_ascii_script(query: str) -> bool:
    """Detect non-ASCII scripts (e.g., Devanagari) excluding the rupee sign."""
    return any(ord(ch) > 127 and ch != "₹" for ch in query)


def needs_rewrite(query: str, history: list[dict[str, str]] | None = None) -> bool:
    """Decide whether to call the LLM rewriter before retrieval."""
    q_l = query.strip().lower()
    if history and (
        len(q_l.split()) <= 8
        or q_l.startswith(_FOLLOW_UP_STARTS)
        or re.search(r"\b(?:it|that|this|they|them|those)\b", q_l)
    ):
        return True
    tokens = set(re.findall(r"[a-z]+", q_l))
    if tokens & _CODE_MIX_MARKERS:
        return True
    return _has_non_ascii_script(query)


def rewrite_query(
    query: str,
    history: list[dict[str, str]] | None,
    llm: LLMClient,
    *,
    force: bool = False,
    strict_raise_on_rate_limit: bool = False,
) -> tuple[str, bool, int, int]:
    """Rewrite `query` into clean standalone English without introducing new numbers.

    Returns (rewritten_query, did_rewrite, input_tokens, output_tokens).
    """
    if not force and not needs_rewrite(query, history):
        return query, False, 0, 0

    parts: list[str] = []
    if history:
        parts.append("Conversation history (for resolving references ONLY, never a source of facts):")
        for turn in history[-4:]:
            role = turn.get("role", "user").upper()
            content = turn.get("content", "").strip()
            if content:
                parts.append(f"{role}: {content}")
        parts.append("")
    parts.append(f"Current user question: {query}")
    prompt = "\n".join(parts)

    try:
        resp = llm.generate(prompt, system_prompt=REWRITE_PROMPT, temperature=0.0)
    except RateLimitError:
        if strict_raise_on_rate_limit:
            raise
        logger.warning("Query rewrite hit rate limit; falling back to original query.")
        return query, False, 0, 0
    except LLMError as exc:
        logger.warning("Query rewrite failed (%s); falling back to original query.", exc)
        return query, False, 0, 0

    candidate = resp.text.strip().strip('"').strip("'").splitlines()[0].strip() if resp.text.strip() else ""
    if not candidate:
        return query, False, resp.input_tokens, resp.output_tokens

    # Safety guard: NEVER allow the rewrite to invent new numbers not in query or history!
    allowed_nums = _extract_raw_digits(query)
    if history:
        for turn in history[-4:]:
            allowed_nums |= _extract_raw_digits(turn.get("content", ""))
    cand_nums = _extract_raw_digits(candidate)
    # Allow "1000" <-> "1" only if exact match; otherwise reject invented numbers (e.g. "28 hazar" -> "28000" is ok via unit!).
    extra_nums = cand_nums - allowed_nums
    # Permit multiplying a user-supplied number by 1000 only when "hazar"/"thousand" appears in query.
    has_hazar = bool(re.search(r"\b(?:hazar|hazaar|thousand)\b", query.lower()))
    has_lakh = bool(re.search(r"\b(?:lakh|lakhs|lac)\b", query.lower()))
    filtered_extra = set()
    for n in extra_nums:
        if has_hazar and n.endswith("000") and n[:-3] in allowed_nums:
            continue
        if has_lakh and n.endswith("00000") and n[:-5] in allowed_nums:
            continue
        filtered_extra.add(n)

    if filtered_extra:
        logger.warning(
            "Rejected rewrite introducing unseen numbers %s: original=%r candidate=%r",
            sorted(filtered_extra),
            query,
            candidate,
        )
        return query, False, resp.input_tokens, resp.output_tokens

    logger.info("Query rewritten | original=%r | rewritten=%r", query, candidate)
    return candidate, (candidate.lower() != query.strip().lower()), resp.input_tokens, resp.output_tokens
