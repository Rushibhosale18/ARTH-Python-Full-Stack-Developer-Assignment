import { useEffect, useState } from "react";
import { fetchEval } from "./api";
import type { EvalPayload, EvalSummary } from "./types";

function pct(v?: number): string {
  return v === undefined ? "—" : `${(v * 100).toFixed(1)}%`;
}

function SummaryGrid({ title, note, s }: { title: string; note: string; s?: EvalSummary }) {
  if (!s) return null;
  const items = [
    ["Answer Correctness", pct(s.answer_correctness)],
    ["Status Accuracy", pct(s.status_accuracy)],
    ["Groundedness (det.)", pct(s.groundedness_deterministic)],
    ["Citation Hit", pct(s.citation_hit_accuracy)],
    ["Citation All", pct(s.citation_all_accuracy)],
    ["Abstention Accuracy", pct(s.abstention_accuracy)],
    ["False Abstention", pct(s.false_abstention_rate)],
    ["Latency p50 / p95", `${s.latency_p50_ms ?? "—"} / ${s.latency_p95_ms ?? "—"} ms`],
  ];
  return (
    <section className="eval-section">
      <h3>{title}</h3>
      <p className="eval-note">{note}</p>
      <div className="metric-grid">
        {items.map(([k, v]) => (
          <div key={k} className="metric-card">
            <span className="metric-label">{k}</span>
            <strong className="metric-val">{v}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

export function EvalPage() {
  const [data, setData] = useState<EvalPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    fetchEval()
      .then(setData)
      .catch((e) => setErr(String(e.message || e)));
  }, []);

  if (err) return <div className="error-box">Could not load evaluation data: {err}</div>;
  if (!data) return <div className="empty-state">Loading evaluation results…</div>;

  return (
    <div className="eval-page">
      <SummaryGrid
        title={`Generation — dev (${data.generation_dev?.summary.model ?? ""})`}
        note={`${data.generation_dev?.summary.total_questions ?? 0} questions · Avg ${data.generation_dev?.summary.avg_tokens_per_q ?? "—"} tokens/q`}
        s={data.generation_dev?.summary}
      />
      <SummaryGrid
        title={`Generation — unseen test_v2 (${data.generation_test_v2?.summary.model ?? ""})`}
        note={`${data.generation_test_v2?.summary.total_questions ?? 0} questions · Run ONCE at commit e072cac before Step 1 prompt/model fixes (kept unchanged for holdout integrity).`}
        s={data.generation_test_v2?.summary}
      />

      {data.retrieval_dev && (
        <section className="eval-section">
          <h3>Retrieval Ablation (dev, apples-to-apples evidence metric)</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Config</th>
                  <th>k</th>
                  <th>ev_hit</th>
                  <th>ev_all</th>
                  <th>ev_rec</th>
                  <th>ev_MRR</th>
                  <th>sec_all</th>
                  <th>multi</th>
                  <th>p50 ms</th>
                </tr>
              </thead>
              <tbody>
                {data.retrieval_dev.map((r) => (
                  <tr key={r.config} className={r.config === "TP_D_two_pool_rrf_8_2" ? "row-best" : ""}>
                    <td><code>{r.config}</code></td>
                    <td>{r.k_total}</td>
                    <td>{r.ev_hit.toFixed(3)}</td>
                    <td>{r.ev_all.toFixed(3)}</td>
                    <td>{r.ev_rec.toFixed(3)}</td>
                    <td>{r.ev_mrr.toFixed(3)}</td>
                    <td>{r.sec_all === null ? "N/A" : r.sec_all.toFixed(3)}</td>
                    <td>{r.sec_multi_all === null ? "N/A" : r.sec_multi_all.toFixed(3)}</td>
                    <td>{r.p50_ms.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
