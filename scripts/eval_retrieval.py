"""Phase 2 retrieval ablation harness (A–E, with and without FAQ chunks).

Strictly separates dev (tuning k & relevance gate threshold) from held-out test.
Measures RSS memory before/after loading the embedder and optional reranker.
Saves full per-question diagnostics and threshold curve to:
  data/eval/retrieval_results.json
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings
from app.retrieval.gate import calibrate_threshold_curve
from app.retrieval.hybrid import (
    RetrievedChunk,
    apply_diversity_filter,
    bm25_search,
    dense_search,
    reciprocal_rank_fusion,
)
from app.retrieval.indexer import (
    RetrievalIndex,
    build_index,
    get_embedder,
    load_chunks_jsonl,
)
from app.retrieval.reranker import CrossEncoderReranker
from app.schemas import Chunk

EVAL_SET_PATH = REPO_ROOT / "data" / "eval" / "eval_set.json"
OUT_JSON = REPO_ROOT / "data" / "eval" / "retrieval_results.json"

_NUM_OR_CODE_RE = re.compile(r"₹[\d,\.]+l?|\d+(?:\.\d+)?%|t\+\d+|\b\d{3,}\b", re.IGNORECASE)


def get_rss_mb() -> float:
    """Return current process RSS memory in MB (Windows & POSIX, zero extra deps)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        return 0.0
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _baseline_chunk_matches(chunk: Chunk, req: dict[str, Any], expected_answer: str) -> bool:
    """Transparent heuristic for naive 700/100 chunks (which lack section metadata)."""
    if chunk.document != req["document"]:
        return False
    txt_l = chunk.text.lower()
    sec = req["section"]
    if re.search(rf"\bsection\s+{re.escape(sec)}\b", txt_l):
        return True
    ans_toks = [t.lower().replace(",", "") for t in _NUM_OR_CODE_RE.findall(expected_answer)]
    if ans_toks:
        chunk_norm = txt_l.replace(",", "")
        if any(t in chunk_norm for t in ans_toks):
            return True
    return False


def _structured_chunk_matches(chunk: Chunk, req: dict[str, Any]) -> bool:
    """Strict label match by (document, section, block_type)."""
    return (
        chunk.document == req["document"]
        and chunk.section_number == req["section"]
        and chunk.block_type in req["block_types"]
    )


def score_query(
    retrieved: list[RetrievedChunk],
    item: dict[str, Any],
    *,
    is_baseline: bool = False,
) -> dict[str, Any]:
    """Compute hit@k, all_hit@k (strict multi-chunk), recall@k, precision@k, and MRR."""
    reqs: list[dict[str, Any]] = item["required_sources"]
    if not item["is_answerable"] or not reqs:
        return {
            "skipped_unanswerable": True,
            "retrieved_ids": [
                f"{rc.chunk.chunk_id}({rc.chunk.document}:s{rc.chunk.section_number}:{rc.chunk.block_type})"
                for rc in retrieved
            ],
        }

    def matches(c: Chunk, r: dict[str, Any]) -> bool:
        if is_baseline:
            return _baseline_chunk_matches(c, r, item["expected_answer"])
        return _structured_chunk_matches(c, r)

    matched_req_idx: set[int] = set()
    rel_retrieved = 0
    first_rel_rank: int | None = None

    for rank, rc in enumerate(retrieved, start=1):
        hit_any_req = False
        for ri, req in enumerate(reqs):
            if matches(rc.chunk, req):
                matched_req_idx.add(ri)
                hit_any_req = True
        if hit_any_req:
            rel_retrieved += 1
            if first_rel_rank is None:
                first_rel_rank = rank

    k = max(1, len(retrieved))
    missing_reqs = [reqs[i] for i in range(len(reqs)) if i not in matched_req_idx]
    return {
        "skipped_unanswerable": False,
        "hit": 1.0 if matched_req_idx else 0.0,
        "all_hit": 1.0 if len(matched_req_idx) == len(reqs) else 0.0,
        "recall": len(matched_req_idx) / len(reqs),
        "precision": rel_retrieved / k,
        "mrr": (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0,
        "is_multi_chunk": len(reqs) > 1,
        "missing_sources": missing_reqs,
        "retrieved_ids": [
            f"{rc.chunk.chunk_id}({rc.chunk.document}:s{rc.chunk.section_number}:{rc.chunk.block_type})"
            for rc in retrieved
        ],
    }


def percentile_float(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return round(s[idx], 2)


def run_config(
    config_name: str,
    index: RetrievalIndex,
    items: list[dict[str, Any]],
    *,
    mode: str,
    top_k: int,
    reranker: CrossEncoderReranker | None = None,
    use_diversity: bool = False,
    is_baseline: bool = False,
    rerank_candidates: int = 15,
) -> dict[str, Any]:
    """Run one retrieval configuration across `items`."""
    per_q: list[dict[str, Any]] = []
    latencies: list[float] = []
    ans_top_dense: list[float] = []
    unans_top_dense: list[float] = []

    for it in items:
        q_text = it["retrieval_query"]
        t0 = time.perf_counter()

        cand_n = max(top_k, rerank_candidates) if (mode in ("hybrid", "rerank") or use_diversity) else top_k
        d_hits = dense_search(index, q_text, top_n=cand_n)
        top_sim = d_hits[0].dense_score if d_hits and d_hits[0].dense_score is not None else 0.0

        if mode == "dense":
            ranked = d_hits
        elif mode == "hybrid":
            b_hits = bm25_search(index, q_text, top_n=cand_n)
            ranked = reciprocal_rank_fusion(d_hits, b_hits, k_rrf=settings.rrf_k)
        elif mode == "rerank":
            b_hits = bm25_search(index, q_text, top_n=cand_n)
            fused = reciprocal_rank_fusion(d_hits, b_hits, k_rrf=settings.rrf_k)[:rerank_candidates]
            assert reranker is not None
            ranked = reranker.rerank(q_text, fused, top_k=len(fused))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if use_diversity:
            final = apply_diversity_filter(ranked, top_k=top_k, max_jaccard=0.85)
        else:
            final = ranked[:top_k]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        if it["is_answerable"]:
            ans_top_dense.append(top_sim)
        else:
            unans_top_dense.append(top_sim)

        sc = score_query(final, it, is_baseline=is_baseline)
        per_q.append(
            {
                "id": it["id"],
                "split": it["split"],
                "type": it["type"],
                "question": it["question"],
                "retrieval_query": q_text,
                "is_answerable": it["is_answerable"],
                "top_dense_sim": round(top_sim, 4),
                "latency_ms": round(elapsed_ms, 2),
                "required_sources": it["required_sources"],
                **sc,
            }
        )

    scored = [r for r in per_q if not r["skipped_unanswerable"]]
    multi = [r for r in scored if r["is_multi_chunk"]]
    n = len(scored)
    summary = {
        "config": config_name,
        "k": top_k,
        "n_answerable": n,
        "n_multi_chunk": len(multi),
        "hit_at_k": round(sum(r["hit"] for r in scored) / n, 4),
        "all_hit_at_k": round(sum(r["all_hit"] for r in scored) / n, 4),
        "multi_chunk_all_hit": round(sum(r["all_hit"] for r in multi) / len(multi), 4) if multi else 0.0,
        "recall_at_k": round(sum(r["recall"] for r in scored) / n, 4),
        "precision_at_k": round(sum(r["precision"] for r in scored) / n, 4),
        "mrr": round(sum(r["mrr"] for r in scored) / n, 4),
        "latency_p50_ms": percentile_float(latencies, 0.50),
        "latency_p95_ms": percentile_float(latencies, 0.95),
        "ans_top_dense_mean": round(sum(ans_top_dense) / len(ans_top_dense), 4) if ans_top_dense else 0.0,
        "unans_top_dense_mean": round(sum(unans_top_dense) / len(unans_top_dense), 4) if unans_top_dense else 0.0,
        "ans_top_dense_scores": [round(s, 4) for s in ans_top_dense],
        "unans_top_dense_scores": [round(s, 4) for s in unans_top_dense],
    }
    return {"summary": summary, "per_question": per_q}


def evaluate_gate(per_q: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Compute exact pass/block counts on a split at `threshold`."""
    ans_blocked = [r["id"] for r in per_q if r["is_answerable"] and r["top_dense_sim"] < threshold]
    unans_passed = [r["id"] for r in per_q if not r["is_answerable"] and r["top_dense_sim"] >= threshold]
    n_ans = sum(1 for r in per_q if r["is_answerable"])
    n_unans = sum(1 for r in per_q if not r["is_answerable"])
    return {
        "threshold": threshold,
        "n_answerable": n_ans,
        "answerable_wrongly_blocked": len(ans_blocked),
        "answerable_wrongly_blocked_ids": ans_blocked,
        "n_unanswerable": n_unans,
        "unanswerable_wrongly_passed": len(unans_passed),
        "unanswerable_wrongly_passed_ids": unans_passed,
    }


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===", flush=True)
    hdr = f"{'Config':<28} {'k':>2} {'hit@k':>7} {'all@k':>7} {'multi':>7} {'rec@k':>7} {'prec@k':>7} {'MRR':>7} {'p50ms':>7} {'p95ms':>7}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for s in rows:
        print(
            f"{s['config']:<28} {s['k']:>2} {s['hit_at_k']:>7.3f} {s['all_hit_at_k']:>7.3f} "
            f"{s['multi_chunk_all_hit']:>7.3f} {s['recall_at_k']:>7.3f} {s['precision_at_k']:>7.3f} "
            f"{s['mrr']:>7.3f} {s['latency_p50_ms']:>7.1f} {s['latency_p95_ms']:>7.1f}",
            flush=True,
        )


def main() -> None:
    rss_start = get_rss_mb()
    eval_items = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    dev_items = [x for x in eval_items if x["split"] == "dev"]
    test_items = [x for x in eval_items if x["split"] == "test"]
    print(f"RSS start: {rss_start} MB | eval_set: dev={len(dev_items)}, test={len(test_items)}", flush=True)

    c_base = load_chunks_jsonl(settings.processed_dir / "chunks_baseline.jsonl")
    c_nodedup = load_chunks_jsonl(settings.processed_dir / "chunks_nodedup.jsonl")
    c_dedup = load_chunks_jsonl(settings.processed_dir / "chunks.jsonl")
    c_nodedup_nofaq = [c for c in c_nodedup if c.block_type != "faq"]
    c_dedup_nofaq = [c for c in c_dedup if c.block_type != "faq"]

    print(
        f"Chunks: baseline={len(c_base)}, nodedup={len(c_nodedup)}, "
        f"nodedup_no_faq={len(c_nodedup_nofaq)}, dedup={len(c_dedup)}, dedup_no_faq={len(c_dedup_nofaq)}",
        flush=True,
    )

    t_emb = time.perf_counter()
    embedder = get_embedder()
    rss_after_emb = get_rss_mb()
    print(f"Embedder loaded in {time.perf_counter()-t_emb:.1f}s | RSS after embedder: {rss_after_emb} MB", flush=True)

    # Share computed embeddings across indices so subsets embed in 0s.
    emb_cache: dict[str, list[float]] = {}
    t_idx = time.perf_counter()
    idx_base = build_index("baseline", c_base, embedder, rebuild=True, precomputed_embeddings=emb_cache)
    print(f"  indexed baseline ({len(c_base)}) in {time.perf_counter()-t_idx:.1f}s", flush=True)
    idx_nodedup = build_index("nodedup", c_nodedup, embedder, rebuild=True, precomputed_embeddings=emb_cache)
    print(f"  indexed nodedup ({len(c_nodedup)}) total {time.perf_counter()-t_idx:.1f}s", flush=True)
    idx_nodedup_nofaq = build_index("nodedup_no_faq", c_nodedup_nofaq, embedder, rebuild=True, precomputed_embeddings=emb_cache)
    idx_dedup = build_index("dedup", c_dedup, embedder, rebuild=True, precomputed_embeddings=emb_cache)
    idx_dedup_nofaq = build_index("dedup_no_faq", c_dedup_nofaq, embedder, rebuild=True, precomputed_embeddings=emb_cache)
    rss_after_idx = get_rss_mb()
    print(f"All 5 indices built in {time.perf_counter()-t_idx:.1f}s | RSS after indices: {rss_after_idx} MB", flush=True)

    # Run A–D BEFORE loading reranker so we measure exact reranker memory overhead!
    results: dict[str, Any] = {
        "memory_mb": {
            "start": rss_start,
            "after_embedder_load": rss_after_emb,
            "after_indices_built": rss_after_idx,
        },
        "chunk_counts": {
            "baseline": len(c_base),
            "nodedup": len(c_nodedup),
            "nodedup_no_faq": len(c_nodedup_nofaq),
            "dedup": len(c_dedup),
            "dedup_no_faq": len(c_dedup_nofaq),
        },
        "ablation_dev_with_faq": {},
        "ablation_dev_no_faq": {},
        "k_sweep_dev": {},
        "gate_calibration_dev": {},
        "gate_eval": {},
        "test_with_faq": {},
        "test_no_faq": {},
    }

    dev_wf_norr = [
        ("A_baseline_dense", idx_base, "dense", False, True),
        ("B_struct_nodedup_dense", idx_nodedup, "dense", False, False),
        ("C_struct_dedup_dense", idx_dedup, "dense", False, False),
        ("D_dedup_bm25_rrf", idx_dedup, "hybrid", False, False),
        ("D_div_dedup_bm25_rrf_div", idx_dedup, "hybrid", True, False),
    ]
    dev_nf_norr = [
        ("B_nodedup_nofaq_dense", idx_nodedup_nofaq, "dense", False, False),
        ("C_dedup_nofaq_dense", idx_dedup_nofaq, "dense", False, False),
        ("D_dedup_nofaq_bm25_rrf", idx_dedup_nofaq, "hybrid", False, False),
        ("D_div_nofaq_rrf_div", idx_dedup_nofaq, "hybrid", True, False),
    ]

    print("Running dev & test ablations A–D...", flush=True)
    for name, idx, mode, div, is_base in dev_wf_norr:
        results["ablation_dev_with_faq"][name] = run_config(name, idx, dev_items, mode=mode, top_k=5, use_diversity=div, is_baseline=is_base)
        results["test_with_faq"][name] = run_config(name, idx, test_items, mode=mode, top_k=5, use_diversity=div, is_baseline=is_base)
    for name, idx, mode, div, is_base in dev_nf_norr:
        results["ablation_dev_no_faq"][name] = run_config(name, idx, dev_items, mode=mode, top_k=5, use_diversity=div, is_baseline=is_base)
        results["test_no_faq"][name] = run_config(name, idx, test_items, mode=mode, top_k=5, use_diversity=div, is_baseline=is_base)

    # Now load reranker and record exact memory delta!
    rss_before_rr = get_rss_mb()
    t_rr = time.perf_counter()
    reranker = CrossEncoderReranker()
    # Warm up once
    _ = reranker.rerank("warmup query", dense_search(idx_dedup, "warmup query", top_n=5), top_k=5)
    rss_after_rr = get_rss_mb()
    results["memory_mb"]["before_reranker_load"] = rss_before_rr
    results["memory_mb"]["after_reranker_load_and_warmup"] = rss_after_rr
    results["memory_mb"]["reranker_delta_mb"] = round(rss_after_rr - rss_before_rr, 1)
    print(f"Reranker loaded+warmed in {time.perf_counter()-t_rr:.1f}s | RSS: {rss_before_rr} -> {rss_after_rr} MB (delta={rss_after_rr-rss_before_rr:.1f} MB)", flush=True)

    # Run E (reranker) on dev & test
    results["ablation_dev_with_faq"]["E_dedup_rrf_rerank"] = run_config("E_dedup_rrf_rerank", idx_dedup, dev_items, mode="rerank", top_k=5, reranker=reranker)
    results["test_with_faq"]["E_dedup_rrf_rerank"] = run_config("E_dedup_rrf_rerank", idx_dedup, test_items, mode="rerank", top_k=5, reranker=reranker)
    results["ablation_dev_no_faq"]["E_dedup_nofaq_rrf_rerank"] = run_config("E_dedup_nofaq_rrf_rerank", idx_dedup_nofaq, dev_items, mode="rerank", top_k=5, reranker=reranker)
    results["test_no_faq"]["E_dedup_nofaq_rrf_rerank"] = run_config("E_dedup_nofaq_rrf_rerank", idx_dedup_nofaq, test_items, mode="rerank", top_k=5, reranker=reranker)

    # k sweep on DEV ONLY (k=3, 5, 8)
    print("Running dev k-sweep (k=3, 5, 8)...", flush=True)
    sweep_rows = []
    for k in (3, 5, 8):
        for label, idx, mode, rr in [
            (f"D_with_faq_k{k}", idx_dedup, "hybrid", None),
            (f"E_with_faq_k{k}", idx_dedup, "rerank", reranker),
            (f"D_no_faq_k{k}", idx_dedup_nofaq, "hybrid", None),
            (f"E_no_faq_k{k}", idx_dedup_nofaq, "rerank", reranker),
        ]:
            res = run_config(label, idx, dev_items, mode=mode, top_k=k, reranker=rr)
            results["k_sweep_dev"][label] = res["summary"]
            sweep_rows.append(res["summary"])

    # Log k=8 on held-out test for D and E as well (multi-chunk recall check)
    for label, idx, mode, rr, bucket in [
        ("D_dedup_bm25_rrf_k8", idx_dedup, "hybrid", None, "test_with_faq"),
        ("E_dedup_rrf_rerank_k8", idx_dedup, "rerank", reranker, "test_with_faq"),
        ("D_dedup_nofaq_bm25_rrf_k8", idx_dedup_nofaq, "hybrid", None, "test_no_faq"),
        ("E_dedup_nofaq_rrf_rerank_k8", idx_dedup_nofaq, "rerank", reranker, "test_no_faq"),
    ]:
        results[bucket][label] = run_config(label, idx, test_items, mode=mode, top_k=8, reranker=rr)

    # Calibrate relevance gate on DEV ONLY
    d_dev_wf = results["ablation_dev_with_faq"]["D_dedup_bm25_rrf"]
    d_dev_nf = results["ablation_dev_no_faq"]["D_dedup_nofaq_bm25_rrf"]
    d_test_wf = results["test_with_faq"]["D_dedup_bm25_rrf"]
    d_test_nf = results["test_no_faq"]["D_dedup_nofaq_bm25_rrf"]

    curve_wf, thr_wf = calibrate_threshold_curve(
        d_dev_wf["summary"]["ans_top_dense_scores"],
        d_dev_wf["summary"]["unans_top_dense_scores"],
    )
    curve_nf, thr_nf = calibrate_threshold_curve(
        d_dev_nf["summary"]["ans_top_dense_scores"],
        d_dev_nf["summary"]["unans_top_dense_scores"],
    )
    results["gate_calibration_dev"] = {
        "with_faq": {"best_threshold": thr_wf, "curve": curve_wf},
        "no_faq": {"best_threshold": thr_nf, "curve": curve_nf},
    }
    results["gate_eval"] = {
        "with_faq": {
            "dev": evaluate_gate(d_dev_wf["per_question"], thr_wf),
            "test": evaluate_gate(d_test_wf["per_question"], thr_wf),
        },
        "no_faq": {
            "dev": evaluate_gate(d_dev_nf["per_question"], thr_nf),
            "test": evaluate_gate(d_test_nf["per_question"], thr_nf),
        },
    }

    print_table("DEV ABLATION (k=5) — WITH FAQ", [v["summary"] for v in results["ablation_dev_with_faq"].values()])
    print_table("DEV ABLATION (k=5) — WITHOUT FAQ", [v["summary"] for v in results["ablation_dev_no_faq"].values()])
    print_table("DEV k-SWEEP (k=3, 5, 8)", sweep_rows)
    print_table("HELD-OUT TEST — WITH FAQ", [v["summary"] for v in results["test_with_faq"].values()])
    print_table("HELD-OUT TEST — WITHOUT FAQ", [v["summary"] for v in results["test_no_faq"].values()])

    print("\n=== GATE EVALUATION (DEV-CALIBRATED THRESHOLD) ===", flush=True)
    print(json.dumps(results["gate_eval"], indent=2), flush=True)
    print("\n=== MEMORY (MB) ===", flush=True)
    print(json.dumps(results["memory_mb"], indent=2), flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
