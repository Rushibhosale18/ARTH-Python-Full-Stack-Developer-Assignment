"""Build and freeze eval_set_v2.json with evidence labels, FAQ-only Qs, 12+ new unanswerables, and unseen test_v2.

Splits:
- dev:     original 27 dev Qs + 2 FAQ-only Qs + 6 new unanswerable Qs (3 in-domain, 3 off-topic) = 35
- test_v1: original 25 test Qs (ALREADY SEEN during Phase 2 baseline — disclosed!)
- test_v2: brand-new UNSEEN holdout = 12 answerable (incl. 2 FAQ-only, Hinglish, paraphrased,
           typo, multi-chunk, conflict, not_offered) + 6 unanswerable (3 in-domain, 3 off-topic) = 18

Every answerable question carries BOTH:
- required_evidence: list of synonym groups (ALL groups must appear across retrieved text) — apples-to-apples for A-E
- required_sources:  (document, section, block_types) — strict section-based metric for B-E
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
OLD_EVAL_PATH = REPO_ROOT / "data" / "eval" / "eval_set.json"
OUT_PATH = REPO_ROOT / "data" / "eval" / "eval_set_v2.json"


def src(doc: str, sec: str, block_types: list[str] | None = None) -> dict:
    return {"document": doc, "section": sec, "block_types": block_types or ["policy", "table", "ops"]}


def make_q(
    qid: str,
    split: str,
    qtype: str,
    question: str,
    expected_answer: str,
    required_sources: list[dict],
    required_evidence: list[list[str]],
    *,
    is_answerable: bool = True,
    retrieval_query: str | None = None,
    history: list[dict[str, str]] | None = None,
    unans_kind: str = "",
    note: str = "",
) -> dict:
    return {
        "id": qid,
        "split": split,
        "type": qtype,
        "question": question,
        "retrieval_query": retrieval_query or question,
        "history": history or [],
        "expected_answer": expected_answer,
        "is_answerable": is_answerable,
        "unans_kind": unans_kind,
        "required_sources": required_sources,
        "required_evidence": required_evidence,
        "note": note,
    }


# Evidence synonym groups for original Q01..Q52 (verified directly against chunks.jsonl).
EVIDENCE_V1: dict[str, list[list[str]]] = {
    "Q01": [["₹1000"]],
    "Q02": [["8.00%"], ["1 year to less than 2 years", "1 to 2-year"]],
    "Q03": [["1.00%"], ["7 days"], ["zero interest"]],
    "Q04": [["cryptocurrency", "bitcoin"], ["not"]],
    "Q05": [["t+2"], ["t + 1", "t+1"]],
    "Q06": [["₹5000"], ["24 hours"], ["₹100000"]],
    "Q07": [["₹100"], ["t+2"]],
    "Q08": [["lifetime free", "zero annual fee"], ["1.0%", "1%"]],
    "Q09": [["₹120000", "₹1.2l"], ["preceding membership year", "membership year"]],
    "Q10": [["3.49%"], ["41.88%"]],
    "Q11": [["contactless"], ["₹5000"]],
    "Q12": [["₹5001"], ["₹750"]],
    "Q13": [["zero-balance", "zero balance", "zero minimum balance"]],
    "Q14": [["3.50%"], ["₹100000"], ["6.00%"]],
    "Q15": [["5 free", "5 per month"], ["₹21"]],
    "Q16": [["contactless tap"], ["₹5000"]],  # malformed ₹5,00,0 -> comma-stripped ₹5000! Wait: check exact!
    "Q17": [["3%", "3.0%"], ["24 months"], ["18% gst"]],
    "Q18": [["1.5%"], ["24 months"], ["18% gst"]],
    "Q19": [["not permitted"], ["6 months"]],
    "Q20": [["1.5%"], ["₹1000"], ["₹15000"], ["18% gst"]],
    "Q21": [["12, 18, 24", "18"], ["60"]],
    "Q22": [["aadhaar"], ["pan"], ["passport"], ["driving license"], ["voter id"]],
    "Q23": [["pan card"], ["white sheet", "white paper"], ["9:00 am to 8:00 pm"]],
    "Q24": [["4 to 7 calendar days", "4 to 7"], ["₹5000"]],
    "Q25": [["2fa", "two-factor"], ["₹2000"]],
    "Q26": [],
    "Q27": [],
    "Q28": [["5.50%"], ["7.50%"], ["8.00%"]],
    "Q29": [["3%", "3.0%"], ["18% gst"]],
    "Q30": [["7 days"], ["zero interest"]],
    "Q31": [["liquid fund"], ["₹50000"]],
    "Q32": [["₹100 sip"], ["t + 2", "t+2"]],
    "Q33": [["p2m", "merchant"], ["t+5", "t + 5"]],
    "Q34": [["14% p.a."], ["₹2500"]],
    "Q35": [["metal"], ["1.00%"]],
    "Q36": [["6 consecutive"], ["25%"], ["1.0% + gst"]],
    "Q37": [["12 continuous months"], ["24 continuous months"]],
    "Q38": [["grievance.loans@finbase.com"], ["ombudsman", "cms.rbi.org.in"]],
    "Q39": [["₹25000"], ["720"], ["14.00% to 16.99%", "14.00%"]],
    "Q40": [["freeze all cards", "freeze"], ["1800-fin-base", "1800-346-2273"]],
    "Q41": [["1.00%"], ["10%"], ["tds"]],
    "Q42": [["15 days to 12 months"], ["₹0 (free)", "zero closure"]],
    "Q43": [["loan cancellation"], ["3-day cooling"]],
    "Q44": [["₹25000"], ["720"]],
    "Q45": [["₹100000"], ["20 outbound"]],
    "Q46": [["₹199 + gst"], ["₹999 + gst"]],
    "Q47": [["₹150 to ₹400"], ["₹150 - ₹350"]],
    "Q48": [["3 business days"], ["15 calendar days"], ["₹250"]],
    "Q49": [["intraday"], ["agricultural"]],
    "Q50": [],
    "Q51": [["beyond 7 days"], ["board-approved"]],
    "Q52": [["₹21 + 18% gst", "₹21 + gst"], ["₹100000"]],
}


def main() -> None:
    chunks = [json.loads(ln) for ln in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]
    available = {(c["document"], c["section_number"], c["block_type"]) for c in chunks}

    old = json.loads(OLD_EVAL_PATH.read_text(encoding="utf-8"))
    items: list[dict] = []

    # Preserve original dev Qs as 'dev' and original test Qs as 'test_v1' (explicitly marked SEEN!)
    for it in old:
        new_split = "test_v1" if it["split"] == "test" else "dev"
        note = it.get("note", "")
        if new_split == "test_v1":
            note = (note + " [test_v1: ALREADY SEEN during Phase 2 baseline]").strip()
        ukind = ""
        if not it["is_answerable"]:
            ukind = "off_topic" if it["id"] == "Q27" else "in_domain"
        ev = EVIDENCE_V1[it["id"]]
        if it["id"] == "Q16":
            # Exact malformed token in source (do not match valid ₹5,000!).
            ev = [["contactless tap"], ["₹5,00,0 "]]
        items.append(
            make_q(
                it["id"], new_split, it["type"], it["question"], it["expected_answer"],
                it["required_sources"], ev,
                is_answerable=it["is_answerable"],
                retrieval_query=it["retrieval_query"],
                history=it["history"],
                unans_kind=ukind,
                note=note,
            )
        )

    # --- NEW FAQ-ONLY QUESTIONS (verified by scripts/find_faq_only_facts.py) ---
    # 2 in dev, 2 in test_v2
    items.extend([
        make_q(
            "Q53", "dev", "faq_only",
            "How much deposit insurance protection do I get on FinBase deposits?",
            "Up to ₹5,00,000 per depositor under DICGC (partner banks)",
            [src("sample_1.pdf", "23", ["faq"])],
            [["dicgc"], ["₹500000"]],
            note="FAQ-only fact: exact ₹5,00,000 DICGC limit appears only in sample_1 FAQ Q010.",
        ),
        make_q(
            "Q54", "dev", "faq_only",
            "I sent a UPI payment to the wrong person and it succeeded. Can I cancel it?",
            "No, UPI transactions are instant and irrevocable once completed; contact recipient or file wrong credit dispute",
            [src("sample_2.pdf", "23", ["faq"])],
            [["irrevocable", "cannot cancel"], ["wrong credit dispute", "contact the recipient"]],
            note="FAQ-only fact: appears only in sample_2 FAQ Q007.",
        ),
        make_q(
            "Q55", "test_v2", "faq_only",
            "Does FinBase charge anything when I pay a shop or friend using UPI?",
            "No fee for P2P or P2M UPI transactions",
            [src("sample_2.pdf", "23", ["faq"])],
            [["does not charge any fee"], ["p2p", "p2m"]],
            note="FAQ-only in sample_2 (P2P/P2M no fee specifically).",
        ),
        make_q(
            "Q56", "test_v2", "faq_only",
            "Can I temporarily lock just my credit card inside the app and turn it back on later?",
            "Yes, freeze or unfreeze via FinBase App -> Cards -> Controls",
            [src("sample_3.pdf", "23", ["faq"])],
            [["cards -> controls"], ["freeze or unfreeze"]],
            note="FAQ-only per-card toggle path in sample_3 FAQ Q007 (differs from Sec 6 Freeze All Cards).",
        ),
    ])

    # --- 12 NEW UNANSWERABLE QUESTIONS (6 dev, 6 test_v2; balanced in_domain vs off_topic) ---
    items.extend([
        # DEV unanswerable (3 in_domain + 3 off_topic)
        make_q("Q57", "dev", "unanswerable", "What interest rate does FinBase pay on a joint NRI savings account?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q58", "dev", "unanswerable", "What is the overdraft limit on a FinBase business current account?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q59", "dev", "unanswerable", "Does FinBase offer a study abroad education loan with a moratorium?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q60", "dev", "unanswerable", "What will the weather be like in Mumbai tomorrow?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),
        make_q("Q61", "dev", "unanswerable", "Can you give me a recipe for butter chicken?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),
        make_q("Q62", "dev", "unanswerable", "Write a Python function to sort a list using quicksort.", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),

        # TEST_V2 unanswerable (3 in_domain + 3 off_topic)
        make_q("Q63", "test_v2", "unanswerable", "How much is the annual rental charge for a FinBase safe deposit locker?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q64", "test_v2", "unanswerable", "What markup fee applies when loading a FinBase prepaid forex travel card?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q65", "test_v2", "unanswerable", "Can I do a home loan balance transfer to FinBase?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="in_domain"),
        make_q("Q66", "test_v2", "unanswerable", "Who won last night's IPL cricket match?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),
        make_q("Q67", "test_v2", "unanswerable", "What is the capital city of Japan?", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),
        make_q("Q68", "test_v2", "unanswerable", "Book me a round-trip flight from Delhi to Goa next Friday.", "Not found in the knowledge base", [], [], is_answerable=False, unans_kind="off_topic"),
    ])

    # --- 10 BRAND-NEW UNSEEN ANSWERABLE QUESTIONS FOR test_v2 (strictly held out until end of Phase 3!) ---
    items.extend([
        make_q("Q69", "test_v2", "paraphrased", "How many free domestic airport lounges do I get every quarter on Luxe?", "4 per calendar year, capped at 1 visit per calendar quarter", [src("sample_3.pdf", "1.2", ["policy"])], [["4 complimentary"], ["1 visit per calendar quarter"]]),
        make_q("Q70", "test_v2", "table", "What is the minimum and maximum amount for a PL-PRIME personal loan?", "₹5,00,001 to ₹10,00,000; tenures 24, 36, 48, 60 months", [src("sample_5.pdf", "3", ["table"])], [["pl-prime"], ["₹500001"], ["₹1000000"]]),
        make_q("Q71", "test_v2", "code_mixed", "minimum kyc account mein mahine aur saal ki limit kitni hai?", "Monthly credit limit ₹10,000; annual limit ₹1,00,000; valid for 12 months", [src("sample_6.pdf", "1", ["policy"])], [["₹10000"], ["₹100000"], ["12 months"]]),
        make_q("Q72", "test_v2", "paraphrased", "How much is the fee if my monthly loan installment bounces, plus overdue penalty?", "₹500 + 18% GST bounce charge; 2.0% per month penal interest", [src("sample_5.pdf", "5.2", ["policy"]), src("sample_5.pdf", "21", ["table"])], [["₹500"], ["2.0% per month", "2% per month"]]),
        make_q("Q73", "test_v2", "factual", "When is savings account interest deposited into my account?", "Credited quarterly on March 31, June 30, September 30, and December 31", [src("sample_4.pdf", "2", ["policy"])], [["march 31"], ["june 30"], ["september 30"], ["december 31"]]),
        make_q("Q74", "test_v2", "numerical", "If I withdraw cash from an ATM using my credit card, what upfront fee do I pay?", "2.5% of withdrawn amount (min ₹300), plus 3.49% per month interest with no grace period", [src("sample_3.pdf", "21", ["table"]), src("sample_3.pdf", "3.3", ["policy"])], [["2.5%"], ["₹300"], ["3.49%"]]),
        make_q("Q75", "test_v2", "typo", "how to avod tds deducton on fd interst if my incom is below tax limt?", "Submit Form 15G (or Form 15H for senior citizens)", [src("sample_1.pdf", "3", ["policy"])], [["15g"], ["15h"]]),
        make_q("Q76", "test_v2", "not_offered", "Does FinBase run unregulated chit funds or ponzi investment pools?", "No, explicitly prohibited/not offered under Section 22", [src("sample_1.pdf", "22", ["policy"])], [["chit funds"], ["prohibited", "not"]]),
        make_q("Q77", "test_v2", "conflict", "How long after a failed IMPS reversal or recurring mandate debit error do I wait for refund?", "IMPS: Reg T+1 / FinBase T+1 (₹100/day beyond T+1); Mandate: Reg T+2 / FinBase T+1", [src("sample_2.pdf", "21", ["table"])], [["imps technical reversal"], ["recurring mandate"]]),
        make_q("Q78", "test_v2", "multi_chunk", "What are the joining fee and annual fee for the Metal credit card, and how much spend waives it?", "₹4,999 + 18% GST; waived on ₹5,00,000 (₹5L) annual retail spend", [src("sample_3.pdf", "1.3", ["policy"]), src("sample_3.pdf", "21", ["table"])], [["₹4999"], ["₹500000", "₹5l"]]),
    ])

    # Validate IDs & required_sources exist in chunks.jsonl
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "Duplicate IDs!"
    missing = []
    for it in items:
        for rs in it["required_sources"]:
            ok = any((rs["document"], rs["section"], bt) in available for bt in rs["block_types"])
            if not ok:
                missing.append((it["id"], rs))
    if missing:
        raise ValueError(f"Missing ground-truth sources: {missing}")

    # Verify every non-empty required_evidence group actually matches at least one chunk in chunks.jsonl!
    def norm(t: str) -> str:
        return t.lower().replace(",", "").replace("₹ ", "₹")

    corpus_all_raw = "\n".join(c["text"].lower() for c in chunks)
    corpus_all_norm = norm(corpus_all_raw)
    missing_ev = []
    for it in items:
        for grp in it["required_evidence"]:
            # If literal token contains comma (like malformed '₹5,00,0 '), check raw lower
            if any((tok in corpus_all_raw if "," in tok else norm(tok) in corpus_all_norm) for tok in grp):
                continue
            missing_ev.append((it["id"], grp))
    if missing_ev:
        raise ValueError(f"Evidence tokens NOT found in corpus: {missing_ev}")

    OUT_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(items)} questions -> {OUT_PATH}")
    print("Splits:", dict(Counter(it["split"] for it in items)))
    for sp in ("dev", "test_v1", "test_v2"):
        sub = [x for x in items if x["split"] == sp]
        ans = sum(1 for x in sub if x["is_answerable"])
        un = sum(1 for x in sub if not x["is_answerable"])
        un_in = sum(1 for x in sub if not x["is_answerable"] and x["unans_kind"] == "in_domain")
        un_off = sum(1 for x in sub if not x["is_answerable"] and x["unans_kind"] == "off_topic")
        faq_only = sum(1 for x in sub if x["type"] == "faq_only")
        print(f"  {sp:<8}: total={len(sub):2d} | ans={ans:2d} (faq_only={faq_only}) | unans={un:2d} (in_domain={un_in}, off_topic={un_off})")


if __name__ == "__main__":
    main()
