import { useState } from "react";
import type { Citation } from "./types";

export function SourceCard({ citation }: { citation: Citation }) {
  const [open, setOpen] = useState(false);
  const pages =
    citation.page_start === citation.page_end
      ? `p. ${citation.page_start}`
      : `pp. ${citation.page_start}–${citation.page_end}`;

  return (
    <div className="source-card">
      <button type="button" className="source-header" onClick={() => setOpen((v) => !v)}>
        <div className="source-meta">
          <span className="source-doc">{citation.document_title}</span>
          <span className="source-sub">
            {citation.document} · Section {citation.section_number}: {citation.section_title} · {pages}
          </span>
        </div>
        <div className="source-badges">
          <span className={`pill pill-${citation.block_type}`}>{citation.block_type}</span>
          {citation.retrieval_relevance !== null && (
            <span className="rel-tag" title="Dense cosine retrieval relevance (not confidence)">
              rel {citation.retrieval_relevance.toFixed(2)}
            </span>
          )}
          <span className="chevron">{open ? "▲" : "▼"}</span>
        </div>
      </button>
      {citation.malformed_values.length > 0 && (
        <div className="malformed-banner">
          Malformed source value detected: {citation.malformed_values.join(", ")} — preserved verbatim.
        </div>
      )}
      {open && <pre className="source-body">{citation.text}</pre>}
    </div>
  );
}
