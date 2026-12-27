import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { fetchSuggestions, resetChat, sendChat } from "./api";
import { EvalPage } from "./EvalPage";
import { SourceCard } from "./SourceCard";
import type { ChatResponse, Suggestion } from "./types";

interface Message {
  id: string;
  role: "user" | "assistant" | "error";
  text: string;
  data?: ChatResponse;
}

const STATUS_META: Record<string, { label: string; cls: string }> = {
  answered: { label: "Answered", cls: "badge-answered" },
  not_offered: { label: "Not Offered", cls: "badge-not-offered" },
  not_found: { label: "Not Found", cls: "badge-not-found" },
  conflict: { label: "Conflicting Sources", cls: "badge-conflict" },
  clarify: { label: "Clarification Needed", cls: "badge-clarify" },
};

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
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchSuggestions().then(setSuggestions).catch(() => {});
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const groupedSuggestions = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const s of suggestions) {
      map.set(s.category, [...(map.get(s.category) ?? []), s.question]);
    }
    return Array.from(map.entries());
  }, [suggestions]);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || loading) return;
    setTab("chat");
    setInput("");
    setMessages((prev) => [...prev, { id: newId(), role: "user", text: q }]);
    setLoading(true);
    try {
      const resp = await sendChat(q, convId);
      setMessages((prev) => [
        ...prev,
        { id: newId(), role: "assistant", text: resp.answer, data: resp },
      ]);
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
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>FinBase Support Assistant</h1>
            <p className="subtitle">Grounded RAG over FinBase product policies & schedules</p>
          </div>
        </div>
        <div className="topbar-actions">
          <nav className="tabs" aria-label="Primary">
            <button type="button" className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>
              Chat
            </button>
            <button type="button" className={tab === "eval" ? "active" : ""} onClick={() => setTab("eval")}>
              Evaluation
            </button>
          </nav>
          {tab === "chat" && (
            <button type="button" className="btn-ghost" onClick={handleReset} disabled={loading}>
              Reset
            </button>
          )}
        </div>
      </header>

      <main className="main-area">
        {tab === "eval" ? (
          <EvalPage />
        ) : (
          <div className="chat-layout">
            <div className="messages">
              {messages.length === 0 && (
                <div className="welcome">
                  <h2>Ask about FinBase products, fees, limits, or policies</h2>
                  <p>
                    Every answer is verified against retrieved passages with real document sections and page numbers.
                    Supports English, Hinglish/Marathi, and follow-up questions.
                  </p>
                  <div className="suggestions">
                    {groupedSuggestions.map(([cat, qs]) => (
                      <div key={cat} className="suggestion-group">
                        <span className="suggestion-cat">{cat}</span>
                        <div className="chip-row">
                          {qs.map((q) => (
                            <button key={q} type="button" className="chip" onClick={() => ask(q)}>
                              {q}
                            </button>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m) => {
                if (m.role === "user") {
                  return (
                    <div key={m.id} className="msg msg-user">
                      <div className="bubble">{m.text}</div>
                    </div>
                  );
                }
                if (m.role === "error") {
                  return (
                    <div key={m.id} className="msg msg-assistant">
                      <div className="bubble bubble-error">
                        <span className="badge badge-error">Error</span>
                        <p>{m.text}</p>
                      </div>
                    </div>
                  );
                }
                const d = m.data!;
                const meta = d.fallback_used
                  ? { label: "Fallback (Source Passages)", cls: "badge-error" }
                  : STATUS_META[d.status] ?? { label: d.status, cls: "badge-clarify" };

                return (
                  <div key={m.id} className="msg msg-assistant">
                    <div className={`bubble bubble-${d.fallback_used ? "fallback" : d.status}`}>
                      <div className="msg-head">
                        <span className={`badge ${meta.cls}`}>{meta.label}</span>
                        <span className="msg-meta">
                          {d.latencies.total_ms.toFixed(0)} ms
                          {d.retrieval_relevance !== null && ` · top retrieval rel ${d.retrieval_relevance.toFixed(2)}`}
                        </span>
                      </div>
                      {d.did_rewrite && (
                        <div className="rewrite-note">Interpreted as: “{d.rewritten_query}”</div>
                      )}
                      {d.notice && <div className="notice-line">{d.notice}</div>}
                      <p className="answer-text">{m.text}</p>
                      {d.citations.length > 0 && (
                        <div className="sources">
                          <div className="sources-title">Sources ({d.citations.length})</div>
                          {d.citations.map((c) => (
                            <SourceCard key={c.chunk_id} citation={c} />
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}

              {loading && (
                <div className="msg msg-assistant">
                  <div className="bubble bubble-loading">
                    <span className="spinner" /> Retrieving policy passages and verifying answer…
                  </div>
                </div>
              )}
              <div ref={endRef} />
            </div>

            <form className="composer" onSubmit={handleSubmit}>
              <input
                type="text"
                value={input}
                maxLength={1000}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a question or follow-up (e.g., 'And after 26 months?')…"
                disabled={loading}
              />
              <span className="char-count">{input.length}/1000</span>
              <button type="submit" className="btn-send" disabled={loading || !input.trim()}>
                Send
              </button>
            </form>
          </div>
        )}
      </main>
    </div>
  );
}
