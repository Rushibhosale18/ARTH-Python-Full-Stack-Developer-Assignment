import { useId, useState } from "react";
import type { Citation } from "./types";

const BLOCK_TYPE_LABEL: Record<Citation["block_type"], string> = {
  policy: "Policy",
  table: "Table",
  ops: "Ops",
  faq: "FAQ",
};

export function SourceCard({ citation }: { citation: Citation }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  const pages =
    citation.page_start === citation.page_end
      ? `Page ${citation.page_start}`
      : `Pages ${citation.page_start}–${citation.page_end}`;

  return (
    <article className="source-card">
      <button
        type="button"
        className="source-header"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((v) => !v)}
      >
        <div className="source-header-top">
          <span className="source-doc">{citation.document_title}</span>
          <svg
            className={`source-chevron ${open ? "is-open" : ""}`}
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="m6 9 6 6 6-6" />
          </svg>
        </div>

        <div className="source-section-line">
          Section {citation.section_number}: {citation.section_title}
        </div>

        <div className="source-meta-row">
          <span className={`type-tag type-${citation.block_type}`}>
            {BLOCK_TYPE_LABEL[citation.block_type] ?? citation.block_type}
          </span>
          <span className="source-pages">{pages}</span>
          <span className="source-meta-sep" aria-hidden="true">
            ·
          </span>
          <span className="source-file">{citation.document}</span>
          {citation.retrieval_relevance !== null && (
            <>
              <span className="source-meta-sep" aria-hidden="true">
                ·
              </span>
              <span
                className="source-score"
                title="Dense cosine similarity (not a confidence percentage)"
              >
                sim {citation.retrieval_relevance.toFixed(2)}
              </span>
            </>
          )}
        </div>
      </button>

      {citation.malformed_values.length > 0 && (
        <div className="malformed-banner" role="note">
          Malformed source value preserved verbatim: {citation.malformed_values.join(", ")}
        </div>
      )}

      {open && (
        <div id={panelId} className="source-passage-wrap">
          <div className="source-passage-label">Exact source passage</div>
          <pre className="source-passage">{citation.text}</pre>
        </div>
      )}
    </article>
  );
}
