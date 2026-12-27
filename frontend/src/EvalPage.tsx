import { useEffect, useState } from "react";
import { fetchEval } from "./api";
import type { EvalPayload, EvalSummary } from "./types";

function pct(v?: number): string {
  return v === undefined ? "—" : `${(v * 100).toFixed(1)}%`;
}

function frac(v: number | undefined, denom: number | undefined): string | null {
  if (v === undefined || denom === undefined || denom <= 0) return null;
  return `${Math.round(v * denom)} / ${denom}`;
}

function num(v?: number): string {
  return v === undefined ? "—" : v.toLocaleString();
}

function GenerationCard({
  title,
  note,
  splitTag,
  holdout,
  summary,
}: {
  title: string;
  note: string;
  splitTag: string;
  holdout?: boolean;
  summary?: EvalSummary;
}) {
  if (!summary) return null;
  const totalQ = summary.total_questions;
  const nAns = summary.n_answerable;
  const nUnans = summary.n_unanswerable;

  const metrics: Array<{ label: string; value: string; detail: string | null }> = [
    {
      label: "Answer correctness",
      value: pct(summary.answer_correctness),
      detail: frac(summary.answer_correctness, nAns),
    },
    {
      label: "Status accuracy",
      value: pct(summary.status_accuracy),
      detail: frac(summary.status_accuracy, totalQ),
    },
    {
      label: "Groundedness (det.)",
      value: pct(summary.groundedness_deterministic),
      detail: frac(summary.groundedness_deterministic, totalQ),
    },
    {
      label: "Citation hit",
      value: pct(summary.citation_hit_accuracy),
      detail: frac(summary.citation_hit_accuracy, totalQ),
    },
    {
      label: "Citation all",
      value: pct(summary.citation_all_accuracy),
      detail: frac(summary.citation_all_accuracy, totalQ),
    },
    {
      label: "Abstention accuracy",
      value: pct(summary.abstention_accuracy),
      detail: frac(summary.abstention_accuracy, nUnans),
    },
    {
      label: "False abstention",
      value: pct(summary.false_abstention_rate),
      detail: frac(summary.false_abstention_rate, nAns),
    },
    {
      label: "Latency p50 / p95",
      value:
        summary.latency_p50_ms !== undefined && summary.latency_p95_ms !== undefined
          ? `${Math.round(summary.latency_p50_ms)} / ${Math.round(summary.latency_p95_ms)} ms`
          : "—",
      detail: "includes API throttle",
    },
  ];

  return (
    <section className="eval-card" aria-label={title}>
      <div className="eval-card-head">
        <div>
          <h3 className="eval-card-title">{title}</h3>
          <p className="eval-card-sub">{note}</p>
        </div>
        <div className="eval-tags">
          <span className={`eval-tag ${holdout ? "eval-tag-holdout" : "eval-tag-split"}`}>
            Split: {summary.split ?? splitTag}
          </span>
          <span className="eval-tag">Model: {summary.model ?? "—"}</span>
        </div>
      </div>

      <div className="metric-grid">
        {metrics.map((m) => (
          <div key={m.label} className="metric-tile">
            <span className="metric-label">{m.label}</span>
            <strong className="metric-value">{m.value}</strong>
            {m.detail && <span className="metric-detail">{m.detail}</span>}
          </div>
        ))}
      </div>

      <div className="eval-stats-strip">
        <span>
          Questions: <strong>{num(totalQ)}</strong>
          {nAns !== undefined && nUnans !== undefined
            ? ` (${nAns} answerable, ${nUnans} unanswerable)`
            : ""}
        </span>
        <span>
          Fallbacks: <strong>{num(summary.fallback_count)}</strong>
        </span>
        <span>
          Retries: <strong>{num(summary.retry_count)}</strong>
        </span>
        <span>
          Avg tokens/q: <strong>{num(summary.avg_tokens_per_q)}</strong>
        </span>
        <span>
          Total tokens: <strong>{num(summary.total_tokens)}</strong>
        </span>
        {summary.wall_s !== undefined && (
          <span>
            Wall time: <strong>{summary.wall_s.toFixed(1)} s</strong>
          </span>
        )}
      </div>
    </section>
  );
}

export function EvalPage() {
  const [data, setData] = useState<EvalPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchEval()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((e) => {
        if (active) setErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, []);

  if (err) {
    return (
      <div className="eval-scroll">
        <div className="eval-status-box is-error" role="alert">
          Could not load evaluation results: {err}
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="eval-scroll">
        <div className="eval-status-box" role="status">
          Loading evaluation results…
        </div>
      </div>
    );
  }

  const gateRows = (data.gate_curve_dev ?? []).filter(
    (row) => row.threshold >= 0.44 && row.threshold <= 0.62
  );

  return (
    <div className="eval-scroll">
      <div className="eval-inner">
        <div className="eval-header">
          <h2>Evaluation results</h2>
          <p>
            Measured directly from saved repository evaluation files returned by{" "}
            <code>/api/eval</code>. Every card and table is labelled with its dataset split and
            model.
          </p>
        </div>

        <GenerationCard
          title="End-to-end generation — dev"
          splitTag="dev"
          note="Re-run after prompt/model fixes (product isolation, table-row matching, and transient retry backoff)."
          summary={data.generation_dev?.summary}
        />

        <GenerationCard
          title="End-to-end generation — unseen holdout"
          splitTag="test_v2"
          holdout
          note="Measured once at commit e072cac before the later prompt/model fixes. Not re-run so holdout integrity is preserved."
          summary={data.generation_test_v2?.summary}
        />

        {data.retrieval_dev && data.retrieval_dev.length > 0 && (
          <section className="eval-card" aria-label="Retrieval ablation table">
            <div className="eval-card-head">
              <div>
                <h3 className="eval-card-title">Retrieval ablation (apples-to-apples evidence metric)</h3>
                <p className="eval-card-sub">
                  Selected configuration highlighted: two-pool hybrid RRF (8 policy/table/ops + 2
                  FAQ chunks, reranker disabled).
                </p>
              </div>
              <div className="eval-tags">
                <span className="eval-tag eval-tag-split">Split: dev</span>
                <span className="eval-tag">Model: BAAI/bge-small-en-v1.5</span>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Config</th>
                    <th scope="col">k</th>
                    <th scope="col">ev_hit</th>
                    <th scope="col">ev_all</th>
                    <th scope="col">ev_rec</th>
                    <th scope="col">ev_MRR</th>
                    <th scope="col">sec_all</th>
                    <th scope="col">multi_all</th>
                    <th scope="col">p50 ms</th>
                  </tr>
                </thead>
                <tbody>
                  {data.retrieval_dev.map((row) => {
                    const isSelected = row.config === "TP_D_two_pool_rrf_8_2";
                    return (
                      <tr key={row.config} className={isSelected ? "row-highlight" : undefined}>
                        <td>
                          <code className="config-code">{row.config}</code>
                        </td>
                        <td>{row.k_total}</td>
                        <td>{row.ev_hit.toFixed(3)}</td>
                        <td>{row.ev_all.toFixed(3)}</td>
                        <td>{row.ev_rec.toFixed(3)}</td>
                        <td>{row.ev_mrr.toFixed(3)}</td>
                        <td>{row.sec_all === null ? "N/A" : row.sec_all.toFixed(3)}</td>
                        <td>
                          {row.sec_multi_all === null ? "N/A" : row.sec_multi_all.toFixed(3)}
                        </td>
                        <td>{row.p50_ms.toFixed(1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {gateRows.length > 0 && (
          <section className="eval-card" aria-label="Relevance gate calibration table">
            <div className="eval-card-head">
              <div>
                <h3 className="eval-card-title">Relevance gate calibration</h3>
                <p className="eval-card-sub">
                  Threshold 0.52 blocks clearly off-topic queries without blocking answerable dev
                  questions; in-domain unsupported queries pass to the LLM to return Not found.
                </p>
              </div>
              <div className="eval-tags">
                <span className="eval-tag eval-tag-split">Split: dev</span>
                <span className="eval-tag">Model: BAAI/bge-small-en-v1.5</span>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Threshold</th>
                    <th scope="col">Answerable blocked</th>
                    <th scope="col">Off-topic blocked</th>
                    <th scope="col">In-domain unsupported blocked</th>
                  </tr>
                </thead>
                <tbody>
                  {gateRows.map((row) => {
                    const isChosen = Math.abs(row.threshold - 0.52) < 0.001;
                    return (
                      <tr key={row.threshold} className={isChosen ? "row-highlight" : undefined}>
                        <td>{row.threshold.toFixed(2)}</td>
                        <td>
                          {row.ans_blocked} / {row.ans_total}
                        </td>
                        <td>
                          {row.off_topic_unans_blocked} / {row.off_topic_total}
                        </td>
                        <td>
                          {row.in_domain_unans_blocked} / {row.in_domain_total}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
