"""Find EVERY FAQ-only fact across all 60 distinct FAQs by comparing against non-FAQ text."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
OUT_JSON = REPO_ROOT / "docs" / "faq_only_facts.json"

_NUM_RE = re.compile(
    r"₹\s*[\d,]+(?:\.\d+)?(?:\s*l|\s*lakhs?)?|\d+(?:\.\d+)?%|\b\d[\d,]{1,}\b|\bT\s*\+\s*\d+\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z]{4,}")
_STOP = {
    "under", "section", "clause", "reference", "according", "detailed", "finbase",
    "also", "provided", "within", "after", "before", "into", "from", "with", "that",
    "this", "your", "when", "have", "must", "only", "been", "than", "more", "less",
    "both", "does", "will", "card", "cards", "account", "loan", "deposit", "deposits",
    "payment", "payments", "transaction", "transactions", "policy", "guidelines",
    "manual", "agreement", "rule", "standards", "customer", "customers", "please",
    "check", "using", "each", "over", "above", "below", "between", "such", "their",
    "them", "they", "make", "made", "take", "gives", "given", "available",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "").replace("₹ ", "₹"))


def parse_faq(text: str) -> tuple[str, str]:
    """Extract (question, answer) cleanly even when line 0 joins Q and first sentence of A."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("• ")]
    full = " ".join(lines)
    # Remove leading QNNN:
    full = re.sub(r"^Q\d+\s*:\s*", "", full)
    # Remove trailing [Reference ...].
    full = re.sub(r"\[Reference[^\]]*\]\.?", "", full, flags=re.IGNORECASE).strip()
    # Split on "(... case/query/inquiry N) " marker
    m = re.search(r"\([^)]*\b(?:case|query|inquiry)\s+\d+\)\s*", full, flags=re.IGNORECASE)
    if m:
        return full[: m.start()].strip(), full[m.end() :].strip()
    # Fallback split on '? '
    if "? " in full:
        q_part, a_part = full.split("? ", 1)
        return q_part.strip() + "?", a_part.strip()
    return full, ""


def main() -> None:
    chunks = [json.loads(ln) for ln in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]
    non_faq_by_doc: dict[str, str] = {}
    for c in chunks:
        if c["block_type"] != "faq":
            non_faq_by_doc[c["document"]] = non_faq_by_doc.get(c["document"], "") + "\n" + c["text"]
    non_faq_norm = {doc: norm(txt) for doc, txt in non_faq_by_doc.items()}

    report: list[dict] = []
    for c in chunks:
        if c["block_type"] != "faq":
            continue
        doc = c["document"]
        policy_txt = non_faq_norm[doc]
        policy_words = set(_WORD_RE.findall(policy_txt))
        q_txt, ans = parse_faq(c["text"])
        ans_norm = norm(ans)

        missing_nums = []
        for m in _NUM_RE.findall(ans):
            mn = norm(m)
            # Ignore section refs like "Section 4.2" / "Form 15G"
            if re.search(rf"\bsection\s+{re.escape(mn)}\b", ans_norm):
                continue
            if mn not in policy_txt:
                missing_nums.append(m)

        ans_words = set(_WORD_RE.findall(ans_norm)) - _STOP
        novel_words = sorted(ans_words - policy_words)
        novel_ratio = round(len(novel_words) / max(1, len(ans_words)), 2)

        report.append({
            "chunk_id": c["chunk_id"],
            "document": doc,
            "question": q_txt,
            "answer": ans,
            "missing_nums": sorted(set(missing_nums)),
            "novel_words": novel_words,
            "novel_ratio": novel_ratio,
        })

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print EVERY FAQ that has missing numbers OR >= 3 novel words (potential FAQ-only facts or conflicts!)
    flagged = [r for r in report if r["missing_nums"] or len(r["novel_words"]) >= 3]
    print(f"Scanned {len(report)} distinct FAQs -> {len(flagged)} flagged with missing numbers or >=3 novel words:\n")
    for r in flagged:
        print(f"  {r['chunk_id']} ({r['document']}) miss_nums={r['missing_nums']} novel={len(r['novel_words'])}")
        print(f"    Q: {r['question']}")
        print(f"    A: {r['answer']}")
        print(f"    novel_words: {r['novel_words']}\n")


if __name__ == "__main__":
    main()
