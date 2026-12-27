import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { fetchHealth, fetchSuggestions, resetChat, sendChat } from "./api";
import { EvalPage } from "./EvalPage";
import { SourceCard } from "./SourceCard";
import type { ChatResponse, HealthStatus, Suggestion } from "./types";

interface Message {
  id: string;
  role: "user" | "assistant" | "error";
  text: string;
  data?: ChatResponse;
}

interface CategoryGroup {
  id: string;
  title: string;
  icon: "deposit" | "payments" | "card" | "savings" | "shield" | "globe";
  questions: string[];
}

const STATUS_META: Record<string, { label: string; cls: string }> = {
  answered: { label: "Answered", cls: "badge-answered" },
  not_offered: { label: "Not offered", cls: "badge-not-offered" },
  not_found: { label: "Not found", cls: "badge-not-found" },
  conflict: { label: "Conflicting information", cls: "badge-conflict" },
  clarify: { label: "Clarification needed", cls: "badge-clarify" },
};

const CATEGORY_DEFS: Array<{
  id: string;
  title: string;
  icon: CategoryGroup["icon"];
  match: string[];
}> = [
  { id: "fd", title: "Fixed Deposits", icon: "deposit", match: ["Fixed Deposits"] },
  { id: "upi", title: "UPI & Payments", icon: "payments", match: ["UPI & Payments"] },
  { id: "cards", title: "Credit Cards", icon: "card", match: ["Credit Cards"] },
  {
    id: "savings-loans",
    title: "Savings & Loans",
    icon: "savings",
    match: ["Savings Account", "Personal Loans"],
  },
  {
    id: "kyc-scope",
    title: "KYC & Availability",
    icon: "shield",
    match: ["KYC & Security", "Not Offered"],
  },
  {
    id: "multilingual-limits",
    title: "Multilingual & Limits",
    icon: "globe",
    match: ["Hinglish", "Unanswerable"],
  },
];

function CategoryIcon({ name }: { name: CategoryGroup["icon"] }) {
  const props = {
    width: 16,
    height: 16,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  switch (name) {
    case "deposit":
      return (
        <svg {...props}>
          <path d="M3 10h18" />
          <path d="M5 10v8" />
          <path d="M9 10v8" />
          <path d="M15 10v8" />
          <path d="M19 10v8" />
          <path d="M3 20h18" />
          <path d="m12 4 9 6H3l9-6Z" />
        </svg>
      );
    case "payments":
      return (
        <svg {...props}>
          <path d="M7 17 17 7" />
          <path d="M9 7h8v8" />
          <path d="M5 12a7 7 0 1 0 14 0" />
        </svg>
      );
    case "card":
      return (
        <svg {...props}>
          <rect x="2" y="5" width="20" height="14" rx="2" />
          <path d="M2 10h20" />
          <path d="M6 15h4" />
        </svg>
      );
    case "savings":
      return (
        <svg {...props}>
          <path d="M12 2v20" />
          <path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6" />
        </svg>
      );
    case "shield":
      return (
        <svg {...props}>
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
          <path d="m9 12 2 2 4-4" />
        </svg>
      );
    case "globe":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="9" />
          <path d="M3 12h18" />
          <path d="M12 3a14 14 0 0 1 0 18" />
          <path d="M12 3a14 14 0 0 0 0 18" />
        </svg>
      );
  }
}

function newId(): string {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `conv-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [tab, setTab] = useState<"chat" | "eval">("chat");
  const [convId, setConvId] = useState<string>(() => newId());
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [selectedMsgId, setSelectedMsgId] = useState<string | null>(null);
  const [expandedMobileSources, setExpandedMobileSources] = useState<Record<string, boolean>>({});

  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchSuggestions().then(setSuggestions).catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    const poll = () => {
      fetchHealth()
        .then((res) => {
          if (active) {
            setHealth(res);
            setHealthError(false);
          }
        })
        .catch(() => {
          if (active) {
            setHealth(null);
            setHealthError(true);
          }
        });
    };
    poll();
    const timer = window.setInterval(poll, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const categoryGroups = useMemo<CategoryGroup[]>(() => {
    const byCategory = new Map<string, string[]>();
    for (const s of suggestions) {
      byCategory.set(s.category, [...(byCategory.get(s.category) ?? []), s.question]);
    }
    const assigned = new Set<string>();
    const groups: CategoryGroup[] = CATEGORY_DEFS.map((def) => {
      const questions: string[] = [];
      for (const cat of def.match) {
        assigned.add(cat);
        const list = byCategory.get(cat);
        if (list) questions.push(...list);
      }
      return { id: def.id, title: def.title, icon: def.icon, questions };
    }).filter((g) => g.questions.length > 0);

    // Fallback if backend ever adds a category outside the 6 predefined groups
    const leftovers: string[] = [];
    for (const [cat, qs] of byCategory.entries()) {
      if (!assigned.has(cat)) leftovers.push(...qs);
    }
    if (leftovers.length > 0) {
      if (groups.length >= 6) {
        groups[groups.length - 1].questions.push(...leftovers);
      } else {
        groups.push({ id: "other", title: "More Topics", icon: "globe", questions: leftovers });
      }
    }
    return groups;
  }, [suggestions]);

  const selectedMessage = useMemo(() => {
    if (selectedMsgId) {
      const found = messages.find((m) => m.id === selectedMsgId && m.role === "assistant");
      if (found) return found;
    }
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i];
      if (m.role === "assistant" && (m.data?.citations.length ?? 0) > 0) return m;
    }
    return null;
  }, [messages, selectedMsgId]);

  const healthMeta = useMemo(() => {
    if (healthError) {
      return { cls: "health-pill-err", label: "Offline", detail: "Unable to reach /api/health" };
    }
    if (!health) {
      return { cls: "", label: "Checking…", detail: "Checking service status" };
    }
    const totalChunks = health.policy_chunks + health.faq_chunks;
    if (health.status === "ok" && health.index_ready && health.llm_configured) {
      return {
        cls: "health-pill-ok",
        label: "Online",
        detail: `${health.model} · ${totalChunks} chunks indexed`,
      };
    }
    return {
      cls: "health-pill-warn",
      label: "Degraded",
      detail: `Index ready: ${health.index_ready ? "yes" : "no"} · LLM configured: ${
        health.llm_configured ? "yes" : "no"
      }`,
    };
  }, [health, healthError]);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || loading) return;
    setTab("chat");
    setInput("");
    const userMsgId = newId();
    setMessages((prev) => [...prev, { id: userMsgId, role: "user", text: q }]);
    setLoading(true);
    try {
      const resp = await sendChat(q, convId);
      const assistantId = newId();
      setMessages((prev) => [
        ...prev,
        { id: assistantId, role: "assistant", text: resp.answer, data: resp },
      ]);
      if (resp.citations.length > 0) {
        setSelectedMsgId(assistantId);
      }
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        {
          id: newId(),
          role: "error",
          text: e instanceof Error ? e.message : "Something went wrong. Please retry.",
        },
      ]);
    } finally {
      setLoading(false);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    ask(input);
  }

  async function handleReset() {
    await resetChat(convId).catch(() => {});
    setConvId(newId());
    setMessages([]);
    setInput("");
    setSelectedMsgId(null);
    setExpandedMobileSources({});
    inputRef.current?.focus();
  }

  function toggleMobileSources(msgId: string) {
    setExpandedMobileSources((prev) => ({ ...prev, [msgId]: !prev[msgId] }));
  }

  const panelCitations = selectedMessage?.data?.citations ?? [];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <div className="brand-text">
              <h1 className="brand-title">FinBase Support</h1>
              <p className="brand-subtitle">Grounded policy &amp; fee schedule assistant</p>
            </div>
            <div
              className={`health-pill ${healthMeta.cls}`}
              title={healthMeta.detail}
              role="status"
              aria-live="polite"
              aria-label={`Service status: ${healthMeta.label}. ${healthMeta.detail}`}
            >
              <span className="health-dot" aria-hidden="true" />
              <span>{healthMeta.label}</span>
            </div>
          </div>

          <div className="topbar-controls">
            <nav className="tabs" aria-label="Primary navigation">
              <button
                type="button"
                className={`tab-btn ${tab === "chat" ? "active" : ""}`}
                aria-current={tab === "chat" ? "page" : undefined}
                onClick={() => setTab("chat")}
              >
                Chat
              </button>
              <button
                type="button"
                className={`tab-btn ${tab === "eval" ? "active" : ""}`}
                aria-current={tab === "eval" ? "page" : undefined}
                onClick={() => setTab("eval")}
              >
                Evaluation
              </button>
            </nav>

            {tab === "chat" && (
              <button
                type="button"
                className="btn-header-reset"
                onClick={handleReset}
                disabled={loading || messages.length === 0}
                aria-label="Reset conversation"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
                  <path d="M3 3v5h5" />
                </svg>
                <span>Reset</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="main-area">
        {tab === "eval" ? (
          <EvalPage />
        ) : (
          <div className="workspace">
            <section className="chat-column" aria-label="Support conversation">
              <div className="messages-scroll">
                <div className="messages-inner" role="log" aria-live="polite" aria-relevant="additions">
                  {messages.length === 0 && (
                    <div className="welcome">
                      <div className="welcome-hero">
                        <p className="welcome-eyebrow">Answers from FinBase documents</p>
                        <h2 className="welcome-title">
                          Ask about FinBase products, fees, limits, or policies
                        </h2>
                        <p className="welcome-desc">
                          Responses are grounded strictly in FinBase policy documents, fee tables,
                          and FAQs with exact section numbers and page citations. Supports English,
                          Hinglish/Marathi, and follow-up questions.
                        </p>
                      </div>

                      {categoryGroups.length > 0 && (
                        <div className="category-grid" aria-label="Suggested question categories">
                          {categoryGroups.map((group) => (
                            <article key={group.id} className="category-card">
                              <div className="category-card-head">
                                <span className="category-icon">
                                  <CategoryIcon name={group.icon} />
                                </span>
                                <h3 className="category-title">{group.title}</h3>
                              </div>
                              <div className="category-questions">
                                {group.questions.map((q) => (
                                  <button
                                    key={q}
                                    type="button"
                                    className="question-btn"
                                    onClick={() => ask(q)}
                                  >
                                    <span>{q}</span>
                                    <svg
                                      className="question-btn-arrow"
                                      width="14"
                                      height="14"
                                      viewBox="0 0 24 24"
                                      fill="none"
                                      stroke="currentColor"
                                      strokeWidth="2"
                                      strokeLinecap="round"
                                      strokeLinejoin="round"
                                      aria-hidden="true"
                                    >
                                      <path d="M5 12h14" />
                                      <path d="m12 5 7 7-7 7" />
                                    </svg>
                                  </button>
                                ))}
                              </div>
                            </article>
                          ))}
                        </div>
                      )}

                      <p className="welcome-footnote">
                        When sources disagree, conflicting details are surfaced side by side.
                        Questions outside available documentation return Not found.
                      </p>
                    </div>
                  )}

                  {messages.map((m) => {
                    if (m.role === "user") {
                      return (
                        <div key={m.id} className="msg-row msg-row-user">
                          <div className="bubble-user">{m.text}</div>
                        </div>
                      );
                    }

                    if (m.role === "error") {
                      return (
                        <div key={m.id} className="msg-row msg-row-assistant">
                          <article className="assistant-card assistant-card-error" role="alert">
                            <div className="assistant-head">
                              <span className="status-badge badge-error">
                                <span className="badge-dot" aria-hidden="true" />
                                Error
                              </span>
                            </div>
                            <p className="answer-text">{m.text}</p>
                          </article>
                        </div>
                      );
                    }

                    const d = m.data!;
                    const meta = d.fallback_used
                      ? { label: "Fallback passages", cls: "badge-error" }
                      : STATUS_META[d.status] ?? { label: d.status, cls: "badge-clarify" };
                    const hasCitations = d.citations.length > 0;
                    const isSelected = selectedMessage?.id === m.id && hasCitations;
                    const mobileOpen = Boolean(expandedMobileSources[m.id]);

                    return (
                      <div key={m.id} className="msg-row msg-row-assistant">
                        <article
                          className={`assistant-card assistant-card-${
                            d.fallback_used ? "fallback" : d.status
                          } ${isSelected ? "is-selected" : ""}`}
                        >
                          <div className="assistant-head">
                            <span className={`status-badge ${meta.cls}`}>
                              <span className="badge-dot" aria-hidden="true" />
                              {meta.label}
                            </span>
                            <span
                              className="assistant-meta"
                              title={
                                d.retrieval_relevance !== null
                                  ? "Total response latency and top dense cosine similarity (not a confidence percentage)"
                                  : "Total response latency"
                              }
                            >
                              {d.latencies.total_ms.toFixed(0)} ms
                              {d.retrieval_relevance !== null &&
                                ` · sim ${d.retrieval_relevance.toFixed(2)}`}
                            </span>
                          </div>

                          {d.did_rewrite && (
                            <div className="rewrite-note">
                              <span className="rewrite-label">Interpreted as: </span>
                              {d.rewritten_query}
                            </div>
                          )}

                          {d.notice && (
                            <div className="notice-banner" role="note">
                              {d.notice}
                            </div>
                          )}

                          <p className="answer-text">{m.text}</p>

                          {hasCitations && (
                            <div className="sources-action-row">
                              <button
                                type="button"
                                className={`sources-panel-trigger ${isSelected ? "is-active" : ""}`}
                                aria-pressed={isSelected}
                                onClick={() => setSelectedMsgId(m.id)}
                              >
                                <svg
                                  width="14"
                                  height="14"
                                  viewBox="0 0 24 24"
                                  fill="none"
                                  stroke="currentColor"
                                  strokeWidth="1.9"
                                  strokeLinecap="round"
                                  strokeLinejoin="round"
                                  aria-hidden="true"
                                >
                                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
                                  <path d="M14 2v6h6" />
                                  <path d="M8 13h8" />
                                  <path d="M8 17h6" />
                                </svg>
                                <span>
                                  {isSelected ? "Showing" : "View"} {d.citations.length}{" "}
                                  {d.citations.length === 1 ? "source" : "sources"}
                                </span>
                              </button>

                              <div className="inline-sources">
                                <button
                                  type="button"
                                  className="inline-sources-toggle"
                                  aria-expanded={mobileOpen}
                                  aria-controls={`inline-src-${m.id}`}
                                  onClick={() => toggleMobileSources(m.id)}
                                >
                                  <span className="inline-sources-label">
                                    <svg
                                      width="14"
                                      height="14"
                                      viewBox="0 0 24 24"
                                      fill="none"
                                      stroke="currentColor"
                                      strokeWidth="1.9"
                                      strokeLinecap="round"
                                      strokeLinejoin="round"
                                      aria-hidden="true"
                                    >
                                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
                                      <path d="M14 2v6h6" />
                                    </svg>
                                    Sources ({d.citations.length})
                                  </span>
                                  <svg
                                    className={`source-chevron ${mobileOpen ? "is-open" : ""}`}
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
                                </button>

                                {mobileOpen && (
                                  <div id={`inline-src-${m.id}`} className="inline-sources-list">
                                    {d.citations.map((c) => (
                                      <SourceCard key={c.chunk_id} citation={c} />
                                    ))}
                                  </div>
                                )}
                              </div>
                            </div>
                          )}
                        </article>
                      </div>
                    );
                  })}

                  {loading && (
                    <div className="msg-row msg-row-assistant">
                      <div className="typing-card" role="status" aria-live="polite">
                        <span className="typing-dots" aria-hidden="true">
                          <span />
                          <span />
                          <span />
                        </span>
                        <span>Searching policy passages and verifying citations…</span>
                      </div>
                    </div>
                  )}

                  <div ref={endRef} />
                </div>
              </div>

              <div className="composer-wrap">
                <form className="composer-form" onSubmit={handleSubmit}>
                  <label htmlFor="chat-input" className="sr-only">
                    Ask a support question
                  </label>
                  <div className="composer-box">
                    <input
                      ref={inputRef}
                      id="chat-input"
                      type="text"
                      className="composer-input"
                      value={input}
                      maxLength={1000}
                      onChange={(e) => setInput(e.target.value)}
                      placeholder="Ask a question or follow-up (e.g., “And after 26 months?”)"
                      disabled={loading}
                      autoComplete="off"
                    />
                    <span className="char-count" aria-live="off">
                      {input.length}/1000
                    </span>
                    <button
                      type="submit"
                      className="btn-send"
                      disabled={loading || !input.trim()}
                      aria-label="Send question"
                    >
                      <span>Send</span>
                      <svg
                        width="14"
                        height="14"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <path d="M5 12h14" />
                        <path d="m12 5 7 7-7 7" />
                      </svg>
                    </button>
                  </div>
                </form>
              </div>
            </section>

            <aside className="sources-panel" aria-label="Cited source passages">
              <div className="sources-panel-head">
                <h2 className="sources-panel-title">Sources</h2>
                <span className="sources-panel-count">
                  {panelCitations.length}{" "}
                  {panelCitations.length === 1 ? "passage" : "passages"}
                </span>
              </div>

              <div className="sources-panel-body">
                {selectedMessage && panelCitations.length > 0 ? (
                  <>
                    <div className="sources-panel-context">
                      <strong>Cited for question</strong>
                      {selectedMessage.data?.original_query}
                    </div>
                    {panelCitations.map((c) => (
                      <SourceCard key={c.chunk_id} citation={c} />
                    ))}
                  </>
                ) : (
                  <div className="sources-empty">
                    <svg
                      className="sources-empty-icon"
                      width="28"
                      height="28"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
                      <path d="M14 2v6h6" />
                      <path d="M8 13h8" />
                      <path d="M8 17h6" />
                    </svg>
                    <p>
                      Select a question or send a message to inspect exact policy sections, pages,
                      and passages here.
                    </p>
                  </div>
                )}
              </div>
            </aside>
          </div>
        )}
      </main>
    </div>
  );
}
