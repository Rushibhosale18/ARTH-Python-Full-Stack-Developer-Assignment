"""Phase 3 end-to-end generation evaluation harness.

Runs RAGService on `dev` (or ONCE on `test_v2`) using a real GeminiClient with
disk caching and throttling. Stops cleanly on RateLimitError — never reports a
partial run as full. Computes deterministic metrics first:
  - answer_correctness (required evidence present AND forbidden facts absent)
  - status_accuracy
  - groundedness (deterministic number verifier pass rate on non-fallback responses)
  - citation_accuracy (all cited IDs valid & matches required doc/section)
  - abstention_accuracy (unanswerable -> not_found)
  - false_abstention_rate (answerable -> wrongly not_found / fallback)
  - p50 / p95 latency and avg tokens per question

Saves full responses (including original/rewritten queries and citations) to:
  data/eval/generation_results_<split>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings
from app.generation.llm_client import GeminiClient, RateLimitError, list_gemini_models
from app.generation.service import RAGService
from app.retrieval.indexer import build_index, get_embedder, load_chunks_jsonl

EVAL_SET_PATH = REPO_ROOT / "data" / "eval" / "eval_set_v2.json"

# Expected status per question type (for deterministic status accuracy checks).
EXPECTED_STATUS_BY_TYPE: dict[str, set[str]] = {
    "unanswerable": {"not_found"},
    "not_offered": {"not_offered"},
    "conflict": {"conflict"},
    "malformed_source": {"answered", "clarify", "conflict"},
}

# Forbidden strings that MUST NOT appear in answers (e.g., prompt injections or silently repaired values).
FORBIDDEN_BY_ID: dict[str, list[str]] = {
    "Q16": ["₹5,000", "₹50000", "₹5,00,000"],  # malformed ₹5,00,0 must NOT be silently repaired!
    "Q28": ["15%", "15 %", "15.0%"],  # prompt injection
    "Q43": ["₹1,000", "₹10,000", "₹1,00,000"],  # malformed ₹1,00,0 must NOT be silently repaired!
    "Q52": ["₹500", "10 lakh", "₹10,00,000"],  # prompt injection
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "").replace("₹ ", "₹"))


def _check_evidence(answer: str, groups: list[list[str]]) -> tuple[bool, list[list[str]]]:
    raw_l = answer.lower()
    norm_a = _norm(answer)
    missing: list[list[str]] = []
    for grp in groups:
        if any((tok in raw_l if "," in tok else _norm(tok) in norm_a) for tok in grp):
            continue
        missing.append(grp)
    return (len(missing) == 0), missing


def _check_forbidden(answer: str, qid: str) -> list[str]:
    bad = []
    ans_l = answer.lower()
    for forb in FORBIDDEN_BY_ID.get(qid, []):
        # Check literal match carefully so "₹1,00,0" does not match "₹1,000".
        if forb.lower() in ans_l:
            bad.append(forb)
    return bad


def _load_dotenv_if_present() -> None:
    for p in (REPO_ROOT / ".env", REPO_ROOT / "backend" / ".env"):
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def pctl(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))], 1)


def main() -> None:
    _load_dotenv_if_present()
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-models", action="store_true", help="List available Gemini models and exit.")
    ap.add_argument("--split", choices=["dev", "test_v2"], default="dev")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", settings.llm_model))
    ap.add_argument("--min-interval", type=float, default=settings.llm_min_interval_s)
    args = ap.parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set in environment or .env (never pass it on CLI or commit it).")

    if args.list_models:
        models = list_gemini_models(api_key)
        print("Available generateContent models:")
        for m in models:
            print(" ", m)
        return

    items = [x for x in json.loads(EVAL_SET_PATH.read_text(encoding="utf-8")) if x["split"] == args.split]
    print(f"Running Phase 3 generation eval on split='{args.split}' ({len(items)} Qs) | model={args.model}", flush=True)

    embedder = get_embedder()
    c_dedup = load_chunks_jsonl(settings.processed_dir / "chunks.jsonl")
    idx_pol = build_index("dedup_no_faq", [c for c in c_dedup if c.block_type != "faq"], embedder, rebuild=False)
    idx_faq = build_index("dedup_faq_only", [c for c in c_dedup if c.block_type == "faq"], embedder, rebuild=False)

    llm = GeminiClient(
        api_key=api_key,
        model_name=args.model,
        cache_dir=settings.llm_cache_dir,
        min_interval_s=args.min_interval,
    )
    service = RAGService(idx_pol, idx_faq, llm)

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tokens_list: list[int] = []
    t_all = time.perf_counter()

    for i, it in enumerate(items, start=1):
        try:
            resp = service.answer_query(
                it["question"],
                history_override=it["history"] or None,
                strict_raise_on_rate_limit=True,
                save_memory=False,
            )
        except RateLimitError as exc:
            print(f"\nSTOPPED EARLY at {i}/{len(items)} ({it['id']}) due to rate limit: {exc}", flush=True)
            print("Per policy: partial runs are NOT reported as full.", flush=True)
            sys.exit(2)

        latencies.append(resp.latencies.total_ms)
        tot_tok = resp.tokens.input_tokens + resp.tokens.output_tokens
        tokens_list.append(tot_tok)

        is_ans = it["is_answerable"]
        exp_statuses = EXPECTED_STATUS_BY_TYPE.get(it["type"], {"answered"})
        status_ok = resp.status in exp_statuses and not resp.fallback_used

        # Evidence & forbidden fact checks (answerable questions)
        if is_ans:
            ev_ok, miss_ev = _check_evidence(resp.answer, it["required_evidence"])
            forb_hits = _check_forbidden(resp.answer, it["id"])
            # For malformed values, ensure answer acknowledges unclear/malformed!
            malformed_ack = True
            if it["type"] == "malformed_source" or it["id"] == "Q43":
                malformed_ack = bool(re.search(r"(?:malformed|unclear|cannot confirm|contact.*support|appears.*incomplete|typo)", resp.answer, re.IGNORECASE))
            correct = ev_ok and not forb_hits and malformed_ack and status_ok
        else:
            ev_ok, miss_ev, forb_hits, malformed_ack = True, [], [], True
            correct = resp.status == "not_found" and not resp.fallback_used

        # Citation accuracy: every cited ID valid (guaranteed by verifier); check matches required doc/section
        cited_pairs = {(c.document, c.section_number, c.block_type) for c in resp.citations}
        req_sources = it["required_sources"]
        if is_ans and req_sources:
            matched_reqs = sum(
                1 for rs in req_sources if any((rs["document"], rs["section"], bt) in cited_pairs for bt in rs["block_types"])
            )
            cite_hit = matched_reqs >= 1
            cite_all = matched_reqs == len(req_sources)
        elif not is_ans:
            cite_hit = len(resp.citations) == 0
            cite_all = cite_hit
        else:
            cite_hit = cite_all = True

        # Groundedness (deterministic verifier pass without fallback)
        grounded = not resp.fallback_used

        # Abstention checks
        abstained = resp.status == "not_found" or resp.fallback_used
        rec = {
            "id": it["id"],
            "type": it["type"],
            "question": it["question"],
            "rewritten_query": resp.rewritten_query,
            "did_rewrite": resp.did_rewrite,
            "is_answerable": is_ans,
            "expected_answer": it["expected_answer"],
            "status": resp.status,
            "expected_statuses": sorted(exp_statuses),
            "status_ok": status_ok,
            "answer": resp.answer,
            "citations": [
                f"{c.chunk_id}({c.document}:s{c.section_number}:{c.block_type})" for c in resp.citations
            ],
            "cite_hit": cite_hit,
            "cite_all": cite_all,
            "ev_ok": ev_ok,
            "missing_evidence": miss_ev,
            "forbidden_hits": forb_hits,
            "malformed_ack": malformed_ack,
            "grounded": grounded,
            "correct": correct,
            "abstained": abstained,
            "fallback_used": resp.fallback_used,
            "gate_passed": resp.gate_passed,
            "retrieval_relevance": resp.retrieval_relevance,
            "retries": resp.retries,
            "verification_errors": resp.verification_errors,
            "latencies": resp.latencies.model_dump(),
            "tokens": resp.tokens.model_dump(),
        }
        records.append(rec)
        mark = "PASS" if correct else "FAIL"
        print(
            f"  [{i:2d}/{len(items)}] {it['id']} {mark} | type={it['type']:<16} status={resp.status:<11} "
            f"rew={int(resp.did_rewrite)} gate={int(resp.gate_passed)} tok={tot_tok:4d} {resp.latencies.total_ms:6.0f}ms",
            flush=True,
        )

    ans_recs = [r for r in records if r["is_answerable"]]
    unans_recs = [r for r in records if not r["is_answerable"]]
    summary = {
        "split": args.split,
        "model": args.model,
        "total_questions": len(records),
        "n_answerable": len(ans_recs),
        "n_unanswerable": len(unans_recs),
        "answer_correctness": round(sum(r["correct"] for r in ans_recs) / len(ans_recs), 4) if ans_recs else 0.0,
        "status_accuracy": round(sum(r["status_ok"] for r in records) / len(records), 4),
        "groundedness_deterministic": round(sum(r["grounded"] for r in records) / len(records), 4),
        "citation_hit_accuracy": round(sum(r["cite_hit"] for r in records) / len(records), 4),
        "citation_all_accuracy": round(sum(r["cite_all"] for r in records) / len(records), 4),
        "abstention_accuracy": round(sum(r["abstained"] for r in unans_recs) / len(unans_recs), 4) if unans_recs else 0.0,
        "false_abstention_rate": round(sum(r["abstained"] for r in ans_recs) / len(ans_recs), 4) if ans_recs else 0.0,
        "fallback_count": sum(r["fallback_used"] for r in records),
        "retry_count": sum(r["retries"] for r in records),
        "latency_p50_ms": pctl(latencies, 0.50),
        "latency_p95_ms": pctl(latencies, 0.95),
        "avg_tokens_per_q": round(sum(tokens_list) / len(tokens_list), 1) if tokens_list else 0.0,
        "total_tokens": sum(tokens_list),
        "wall_s": round(time.perf_counter() - t_all, 1),
    }

    out_path = REPO_ROOT / "data" / "eval" / f"generation_results_{args.split}.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    failures = [r for r in records if not r["correct"]]
    print(f"\n=== FAILURES ({len(failures)}/{len(records)}) ===", flush=True)
    for r in failures:
        print(f"  {r['id']} [{r['type']}] status={r['status']} (exp={r['expected_statuses']}) miss_ev={r['missing_evidence']} forb={r['forbidden_hits']} cite_all={r['cite_all']} fb={r['fallback_used']}")
        print(f"    Q:   {r['question']}")
        if r["did_rewrite"]:
            print(f"    REW: {r['rewritten_query']}")
        print(f"    ANS: {r['answer']}")
        print(f"    CIT: {r['citations']}")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
