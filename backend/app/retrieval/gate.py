"""Calibrated relevance gate based on top-1 dense cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass

from app.retrieval.hybrid import RetrievedChunk


@dataclass(frozen=True)
class GateDecision:
    """Outcome of checking top retrieved relevance against the calibrated threshold."""

    passed: bool
    top_dense_score: float
    threshold: float


def check_relevance_gate(
    dense_hits: list[RetrievedChunk],
    threshold: float,
) -> GateDecision:
    """Pass only if the best dense cosine similarity meets or exceeds `threshold`."""
    if not dense_hits:
        return GateDecision(passed=False, top_dense_score=0.0, threshold=threshold)
    top_sim = dense_hits[0].dense_score if dense_hits[0].dense_score is not None else dense_hits[0].score
    return GateDecision(passed=top_sim >= threshold, top_dense_score=round(top_sim, 4), threshold=threshold)


def calibrate_threshold_curve(
    answerable_scores: list[float],
    unanswerable_scores: list[float],
    thresholds: list[float] | None = None,
) -> tuple[list[dict[str, float]], float]:
    """Sweep thresholds on dev scores and pick the highest balanced accuracy (ties -> lower threshold)."""
    grid = thresholds or [round(0.35 + 0.02 * i, 2) for i in range(26)]  # 0.35 .. 0.85
    curve: list[dict[str, float]] = []
    best_thr = grid[0]
    best_bal = -1.0

    for t in grid:
        tp = sum(1 for s in answerable_scores if s >= t)
        fn = len(answerable_scores) - tp
        tn = sum(1 for s in unanswerable_scores if s < t)
        fp = len(unanswerable_scores) - tn

        ans_recall = tp / len(answerable_scores) if answerable_scores else 0.0
        unans_abstain = tn / len(unanswerable_scores) if unanswerable_scores else 0.0
        bal_acc = 0.5 * (ans_recall + unans_abstain)
        curve.append(
            {
                "threshold": t,
                "answerable_pass_rate": round(ans_recall, 4),
                "false_abstention_rate": round(fn / len(answerable_scores), 4) if answerable_scores else 0.0,
                "unanswerable_abstain_rate": round(unans_abstain, 4),
                "false_pass_rate": round(fp / len(unanswerable_scores), 4) if unanswerable_scores else 0.0,
                "balanced_accuracy": round(bal_acc, 4),
            }
        )
        if bal_acc > best_bal:
            best_bal = bal_acc
            best_thr = t

    return curve, best_thr
