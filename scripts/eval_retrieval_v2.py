"""Phase 2 v2 DEV-only evaluation harness: two-pool retrieval + unified evidence metric.

Key rules enforced by code:
- Runs strictly on `split == "dev"` (NEVER runs `test_v2`, which stays unseen until
  the end of Phase 3!). `test_v1` is preserved separately as already seen.
- Reuses persisted ChromaDB/BM25 indices from backend/vector_store/ (only builds the
  tiny 60-chunk `dedup_faq_only` index once).
- Caches query embeddings and reranker scores on disk under backend/vector_store/eval_cache/.
- Saves each ablation's results incrementally as soon as it finishes.
- Runs A–D first (fast); pass `--with-rerank` to run E separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings
from app.retrieval.hybrid import (
    RetrievedChunk,
    bm25_search,
    dense_search,
    reciprocal_rank_fusion,
    two_pool_search,
)
from app.retrieval.indexer import (
    RetrievalIndex,
    build_index,
    get_embedder,
    load_chunks_jsonl,
)

EVAL_SET_PATH = REPO_ROOT / "data" / "eval" / "eval_set_v2.json"
OUT_JSON = REPO_ROOT / "data" / "eval" / "retrieval_results_v2_dev.json"
CACHE_DIR = settings.vector_store_dir / "eval_cache"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "").replace("₹ ", "₹"))


def _chunk_matches_group(text: str, group: list[str]) -> bool:
    raw_l = text.lower()
    norm_t = _norm(text)
    return any((tok in raw_l if "," in tok else _norm(tok) in norm_t) for tok in group)


def score_evidence(retrieved: list[RetrievedChunk], item: dict[str, Any]) -> dict[str, Any]:
    """Apples-to-apples evidence-based relevance metric across ALL configs A–E."""
    groups: list[list[str]] = item["required_evidence"]
    if not item["is_answerable"] or not groups:
        return {"skipped": True}

    found_groups: set[int] = set()
    contributing_chunks = 0
    first_rank: int | None = None

    for rank, rc in enumerate(retrieved, start=1):
        contributed = False
        for gi, grp in enumerate(groups):
            if _chunk_matches_group(rc.chunk.text, grp):
                found_groups.add(gi)
                contributed = True
        if contributed:
            contributing_chunks += 1
            if first_rank is None:
                first_rank = rank

    k = max(1, len(retrieved))
    missing = [groups[i] for i in range(len(groups)) if i not in found_groups]
    return {
        "skipped": False,
        "ev_hit": 1.0 if found_groups else 0.0,
        "ev_all": 1.0 if len(found_groups) == len(groups) else 0.0,
        "ev_rec": len(found_groups) / len(groups),
        "ev_prec": contributing_chunks / k,
        "ev_mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "missing_evidence": missing,
        "is_multi_evidence": len(groups) > 1,
    }


def score_section(retrieved: list[RetrievedChunk], item: dict[str, Any]) -> dict[str, Any]:
    """Strict (document, section, block_type) metric for structured configs B–E."""
    reqs: list[dict[str, Any]] = item["required_sources"]
    if not item["is_answerable"] or not reqs:
        return {"skipped": True}

    matched: set[int] = set()
    rel_chunks = 0
    first_rank: int | None = None

    for rank, rc in enumerate(retrieved, start=1):
        hit_any = False
        for ri, req in enumerate(reqs):
            if (
                rc.chunk.document == req["document"]
                and rc.chunk.section_number == req["section"]
                and rc.chunk.block_type in req["block_types"]
            ):
                matched.add(ri)
                hit_any = True
        if hit_any:
            rel_chunks += 1
            if first_rank is None:
                first_rank = rank

    k = max(1, len(retrieved))
    missing = [reqs[i] for i in range(len(reqs)) if i not in matched]
    return {
        "skipped": False,
        "sec_hit": 1.0 if matched else 0.0,
        "sec_all": 1.0 if len(matched) == len(reqs) else 0.0,
        "sec_rec": len(matched) / len(reqs),
        "sec_prec": rel_chunks / k,
        "sec_mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "is_multi_sec": len(reqs) > 1,
        "missing_sources": missing,
    }


def pctl(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))], 2)


def load_or_save_rerank_cache() -> tuple[dict[str, float], Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "rerank_scores.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), path
    return {}, path


class CachedCrossEncoder:
    """Thin disk-caching wrapper around CrossEncoderReranker so reruns never repeat ONNX scoring."""

    def __init__(self) -> None:
        from app.retrieval.reranker import CrossEncoderReranker

        self.inner = CrossEncoderReranker()
        self.cache, self.cache_path = load_or_save_rerank_cache()

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        uncached_idx: list[int] = []
        uncached_rcs: list[RetrievedChunk] = []
        scores: list[float] = [0.0] * len(candidates)

        for i, rc in enumerate(candidates):
            key = hashlib.sha1(f"{self.inner.model_name}||{query}||{rc.chunk.chunk_id}".encode()).hexdigest()
            if key in self.cache:
                scores[i] = self.cache[key]
            else:
                uncached_idx.append(i)
                uncached_rcs.append(rc)

        if uncached_rcs:
            scored = self.inner.rerank(query, uncached_rcs, top_k=len(uncached_rcs))
            score_by_id = {r.chunk.chunk_id: float(r.score) for r in scored}
            for i, rc in zip(uncached_idx, uncached_rcs, strict=True):
                s = score_by_id[rc.chunk.chunk_id]
                key = hashlib.sha1(f"{self.inner.model_name}||{query}||{rc.chunk.chunk_id}".encode()).hexdigest()
                self.cache[key] = s
                scores[i] = s

        out = [
            RetrievedChunk(
                chunk=rc.chunk,
                score=scores[i],
                dense_score=rc.dense_score,
                bm25_score=rc.bm25_score,
                rrf_score=rc.rrf_score,
                rerank_score=scores[i],
            )
            for i, rc in enumerate(candidates)
        ]
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:top_k]

    def flush(self) -> None:
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")


def run_ablation(
    name: str,
    dev_items: list[dict[str, Any]],
    *,
    kind: str,  # "single" | "two_pool"
    mode: str,  # "dense" | "hybrid" | "rerank"
    idx_main: RetrievalIndex,
    idx_faq: RetrievalIndex | None = None,
    top_k: int = 5,
    k_policy: int = 6,
    k_faq: int = 2,
    reranker: CachedCrossEncoder | None = None,
    is_baseline: bool = False,
) -> dict[str, Any]:
    t_cfg = time.perf_counter()
    per_q: list[dict[str, Any]] = []
    lats: list[float] = []

    for qi, it in enumerate(dev_items, start=1):
        q_text = it["retrieval_query"]
        t0 = time.perf_counter()
        if kind == "single":
            cand_n = max(top_k, 15) if mode in ("hybrid", "rerank") else top_k
            d_hits = dense_search(idx_main, q_text, top_n=cand_n)
            top_sim = d_hits[0].dense_score if d_hits and d_hits[0].dense_score is not None else 0.0
            if mode == "dense":
                final = d_hits[:top_k]
            elif mode == "hybrid":
                b_hits = bm25_search(idx_main, q_text, top_n=cand_n)
                final = reciprocal_rank_fusion(d_hits, b_hits)[:top_k]
            else:
                raise ValueError(mode)
        else:
            assert idx_faq is not None
            p_hits, f_hits, top_sim = two_pool_search(
                idx_main,
                idx_faq,
                q_text,
                k_policy=k_policy,
                k_faq=k_faq,
                mode=mode,
                reranker=reranker,
            )
            final = p_hits + f_hits

        ms = (time.perf_counter() - t0) * 1000.0
        lats.append(ms)

        ev = score_evidence(final, it)
        sec = {"skipped": True} if is_baseline else score_section(final, it)
        per_q.append({
            "id": it["id"],
            "type": it["type"],
            "question": it["question"],
            "is_answerable": it["is_answerable"],
            "unans_kind": it.get("unans_kind", ""),
            "top_dense_sim": round(top_sim, 4),
            "latency_ms": round(ms, 2),
            "retrieved_ids": [
                f"{r.chunk.chunk_id}({r.chunk.document}:s{r.chunk.section_number}:{r.chunk.block_type})"
                for r in final
            ],
            "ev": ev,
            "sec": sec,
        })
        if mode == "rerank" and (qi % 5 == 0 or qi == len(dev_items)):
            print(f"    [{name}] {qi}/{len(dev_items)} queries ({ms:.0f} ms last)", flush=True)

    if reranker is not None:
        reranker.flush()

    ev_scored = [r for r in per_q if not r["ev"]["skipped"]]
    sec_scored = [r for r in per_q if not r["sec"]["skipped"]]
    sec_multi = [r for r in sec_scored if r["sec"]["is_multi_sec"]]

    summary: dict[str, Any] = {
        "config": name,
        "k_total": top_k if kind == "single" else (k_policy + k_faq),
        "k_policy": k_policy if kind == "two_pool" else None,
        "k_faq": k_faq if kind == "two_pool" else None,
        "n_answerable": len(ev_scored),
        "ev_hit": round(sum(r["ev"]["ev_hit"] for r in ev_scored) / len(ev_scored), 4),
        "ev_all": round(sum(r["ev"]["ev_all"] for r in ev_scored) / len(ev_scored), 4),
        "ev_rec": round(sum(r["ev"]["ev_rec"] for r in ev_scored) / len(ev_scored), 4),
        "ev_prec": round(sum(r["ev"]["ev_prec"] for r in ev_scored) / len(ev_scored), 4),
        "ev_mrr": round(sum(r["ev"]["ev_mrr"] for r in ev_scored) / len(ev_scored), 4),
        "sec_hit": None if is_baseline else round(sum(r["sec"]["sec_hit"] for r in sec_scored) / len(sec_scored), 4),
        "sec_all": None if is_baseline else round(sum(r["sec"]["sec_all"] for r in sec_scored) / len(sec_scored), 4),
        "sec_multi_all": None if is_baseline else round(sum(r["sec"]["sec_all"] for r in sec_multi) / len(sec_multi), 4),
        "sec_rec": None if is_baseline else round(sum(r["sec"]["sec_rec"] for r in sec_scored) / len(sec_scored), 4),
        "sec_prec": None if is_baseline else round(sum(r["sec"]["sec_prec"] for r in sec_scored) / len(sec_scored), 4),
        "sec_mrr": None if is_baseline else round(sum(r["sec"]["sec_mrr"] for r in sec_scored) / len(sec_scored), 4),
        "p50_ms": pctl(lats, 0.50),
        "p95_ms": pctl(lats, 0.95),
        "wall_s": round(time.perf_counter() - t_cfg, 2),
    }
    print(
        f"  DONE {name:<28} | ev_hit={summary['ev_hit']:.3f} ev_all={summary['ev_all']:.3f} "
        f"ev_mrr={summary['ev_mrr']:.3f} | sec_all={summary['sec_all']} "
        f"| p50={summary['p50_ms']:.1f}ms ({summary['wall_s']:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "per_question": per_q}


def gate_report(per_q: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ans = [r["top_dense_sim"] for r in per_q if r["is_answerable"]]
    un_in = [r["top_dense_sim"] for r in per_q if not r["is_answerable"] and r["unans_kind"] == "in_domain"]
    un_off = [r["top_dense_sim"] for r in per_q if not r["is_answerable"] and r["unans_kind"] == "off_topic"]
    rows = []
    for t in [round(0.30 + 0.02 * i, 2) for i in range(23)]:  # 0.30..0.74
        rows.append({
            "threshold": t,
            "ans_blocked": sum(1 for s in ans if s < t),
            "ans_total": len(ans),
            "in_domain_unans_blocked": sum(1 for s in un_in if s < t),
            "in_domain_total": len(un_in),
            "off_topic_unans_blocked": sum(1 for s in un_off if s < t),
            "off_topic_total": len(un_off),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rerank", action="store_true", help="Also run E (two-pool reranker) and save.")
    args = ap.parse_args()

    items = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    dev_items = [x for x in items if x["split"] == "dev"]
    assert all(x["split"] == "dev" for x in dev_items), "Guard: DEV only!"
    print(f"Loaded DEV split ONLY: {len(dev_items)} Qs (test_v2 NOT touched!)", flush=True)

    embedder = get_embedder()
    c_base = load_chunks_jsonl(settings.processed_dir / "chunks_baseline.jsonl")
    c_nodedup = load_chunks_jsonl(settings.processed_dir / "chunks_nodedup.jsonl")
    c_dedup = load_chunks_jsonl(settings.processed_dir / "chunks.jsonl")
    c_pol = [c for c in c_dedup if c.block_type != "faq"]
    c_faq = [c for c in c_dedup if c.block_type == "faq"]

    # Reuse persisted ChromaDB/BM25 indices (rebuild=False); only build dedup_faq_only if missing.
    idx_base = build_index("baseline", c_base, embedder, rebuild=False)
    idx_nodedup = build_index("nodedup", c_nodedup, embedder, rebuild=False)
    idx_dedup = build_index("dedup", c_dedup, embedder, rebuild=False)
    idx_pol = build_index("dedup_no_faq", c_pol, embedder, rebuild=False)
    idx_faq = build_index("dedup_faq_only", c_faq, embedder, rebuild=False)
    print("All indices ready (reused persisted stores + dedup_faq_only).", flush=True)

    results: dict[str, Any] = {}
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    results.setdefault("ablations", {})

    def save() -> None:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    specs = [
        ("A_baseline_dense_k5", {"kind": "single", "mode": "dense", "idx_main": idx_base, "top_k": 5, "is_baseline": True}),
        ("A_baseline_dense_k8", {"kind": "single", "mode": "dense", "idx_main": idx_base, "top_k": 8, "is_baseline": True}),
        ("A_baseline_dense_k10", {"kind": "single", "mode": "dense", "idx_main": idx_base, "top_k": 10, "is_baseline": True}),
        ("B_struct_nodedup_dense_k5", {"kind": "single", "mode": "dense", "idx_main": idx_nodedup, "top_k": 5}),
        ("C_dedup_single_dense_k5", {"kind": "single", "mode": "dense", "idx_main": idx_dedup, "top_k": 5}),
        ("D_dedup_single_rrf_k5", {"kind": "single", "mode": "hybrid", "idx_main": idx_dedup, "top_k": 5}),
        ("TP_C_two_pool_dense_6_2", {"kind": "two_pool", "mode": "dense", "idx_main": idx_pol, "idx_faq": idx_faq, "k_policy": 6, "k_faq": 2}),
        ("TP_D_two_pool_rrf_5_2", {"kind": "two_pool", "mode": "hybrid", "idx_main": idx_pol, "idx_faq": idx_faq, "k_policy": 5, "k_faq": 2}),
        ("TP_D_two_pool_rrf_6_1", {"kind": "two_pool", "mode": "hybrid", "idx_main": idx_pol, "idx_faq": idx_faq, "k_policy": 6, "k_faq": 1}),
        ("TP_D_two_pool_rrf_6_2", {"kind": "two_pool", "mode": "hybrid", "idx_main": idx_pol, "idx_faq": idx_faq, "k_policy": 6, "k_faq": 2}),
        ("TP_D_two_pool_rrf_8_2", {"kind": "two_pool", "mode": "hybrid", "idx_main": idx_pol, "idx_faq": idx_faq, "k_policy": 8, "k_faq": 2}),
    ]

    print("\nRunning DEV ablations A–D + Two-Pool sweep...", flush=True)
    for name, kw in specs:
        results["ablations"][name] = run_ablation(name, dev_items, **kw)
        save()

    if args.with_rerank:
        print("\nRunning DEV E (two-pool reranker 6+2) with disk cache...", flush=True)
        rr = CachedCrossEncoder()
        results["ablations"]["TP_E_two_pool_rerank_6_2"] = run_ablation(
            "TP_E_two_pool_rerank_6_2",
            dev_items,
            kind="two_pool",
            mode="rerank",
            idx_main=idx_pol,
            idx_faq=idx_faq,
            k_policy=6,
            k_faq=2,
            reranker=rr,
        )
        save()

    # Compute dev gate curve using TP_D_two_pool_rrf_6_2
    tp_pq = results["ablations"]["TP_D_two_pool_rrf_6_2"]["per_question"]
    results["gate_curve_dev"] = gate_report(tp_pq)
    save()

    # Print Table 1: Unified Evidence Metric
    print("\n=== TABLE 1: DEV UNIFIED EVIDENCE-BASED METRIC (A–E APPLES-TO-APPLES) ===", flush=True)
    hdr1 = f"{'Config':<28} {'k':>3} {'ev_hit':>7} {'ev_all':>7} {'ev_rec':>7} {'ev_prc':>7} {'ev_MRR':>7} {'p50ms':>7} {'p95ms':>7}"
    print(hdr1, flush=True)
    print("-" * len(hdr1), flush=True)
    for v in results["ablations"].values():
        s = v["summary"]
        print(
            f"{s['config']:<28} {s['k_total']:>3} {s['ev_hit']:>7.3f} {s['ev_all']:>7.3f} "
            f"{s['ev_rec']:>7.3f} {s['ev_prec']:>7.3f} {s['ev_mrr']:>7.3f} "
            f"{s['p50_ms']:>7.1f} {s['p95_ms']:>7.1f}",
            flush=True,
        )

    # Print Table 2: Strict Section-Based Metric
    print("\n=== TABLE 2: DEV STRICT SECTION-BASED METRIC (B–E) ===", flush=True)
    hdr2 = f"{'Config':<28} {'k':>3} {'s_hit':>7} {'s_all':>7} {'multi':>7} {'s_rec':>7} {'s_prc':>7} {'s_MRR':>7}"
    print(hdr2, flush=True)
    print("-" * len(hdr2), flush=True)
    for v in results["ablations"].values():
        s = v["summary"]
        if s["sec_hit"] is None:
            print(f"{s['config']:<28} {s['k_total']:>3}     N/A     N/A     N/A     N/A     N/A     N/A", flush=True)
            continue
        print(
            f"{s['config']:<28} {s['k_total']:>3} {s['sec_hit']:>7.3f} {s['sec_all']:>7.3f} "
            f"{s['sec_multi_all']:>7.3f} {s['sec_rec']:>7.3f} {s['sec_prec']:>7.3f} {s['sec_mrr']:>7.3f}",
            flush=True,
        )

    # Print Gate Curve + Exact Unanswerable vs Answerable Scores
    print("\n=== DEV GATE SCORES (TP_D_two_pool_rrf_6_2) ===", flush=True)
    for grp_lbl, filt in [
        ("OFF-TOPIC UNANS", lambda r: not r["is_answerable"] and r["unans_kind"] == "off_topic"),
        ("IN-DOMAIN UNANS", lambda r: not r["is_answerable"] and r["unans_kind"] == "in_domain"),
    ]:
        rows = sorted([r for r in tp_pq if filt(r)], key=lambda x: x["top_dense_sim"])
        print(f"  {grp_lbl}:", [(r["id"], r["top_dense_sim"], r["question"][:48]) for r in rows], flush=True)
    low_ans = sorted([r for r in tp_pq if r["is_answerable"]], key=lambda x: x["top_dense_sim"])[:6]
    print("  LOWEST 6 ANS:  ", [(r["id"], r["type"], r["top_dense_sim"]) for r in low_ans], flush=True)

    print("\n=== DEV GATE CURVE (TP_D_two_pool_rrf_6_2) ===", flush=True)
    for row in results["gate_curve_dev"]:
        if row["threshold"] >= 0.42:
            print(
                f"  thr={row['threshold']:.2f} | ans_blk={row['ans_blocked']}/{row['ans_total']} "
                f"| off_topic_blk={row['off_topic_unans_blocked']}/{row['off_topic_total']} "
                f"| in_domain_blk={row['in_domain_unans_blocked']}/{row['in_domain_total']}",
                flush=True,
            )

    # Print EVERY failure for TP_D_two_pool_rrf_6_2 (and E if run)
    for cfg in ["TP_D_two_pool_rrf_6_2", "TP_D_two_pool_rrf_8_2", "TP_E_two_pool_rerank_6_2"]:
        if cfg not in results["ablations"]:
            continue
        pq = results["ablations"][cfg]["per_question"]
        ev_fails = [r for r in pq if not r["ev"]["skipped"] and r["ev"]["ev_all"] < 1.0]
        sec_fails = [r for r in pq if not r["sec"]["skipped"] and r["sec"]["sec_all"] < 1.0]
        print(f"\n=== {cfg} FAILURES: evidence={len(ev_fails)}, section={len(sec_fails)} ===", flush=True)
        seen_ids = set()
        for r in ev_fails + sec_fails:
            if r["id"] in seen_ids:
                continue
            seen_ids.add(r["id"])
            print(
                f"  {r['id']} [{r['type']}] ev_all={r['ev']['ev_all']} sec_all={r['sec']['sec_all']} "
                f"sim={r['top_dense_sim']} | Q: {r['question']}",
                flush=True,
            )
            if r["ev"]["missing_evidence"]:
                print(f"    MISS_EV:  {r['ev']['missing_evidence']}", flush=True)
            if r["sec"]["missing_sources"]:
                print(f"    MISS_SEC: {r['sec']['missing_sources']}", flush=True)
            print(f"    GOT:      {r['retrieved_ids']}", flush=True)

    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
