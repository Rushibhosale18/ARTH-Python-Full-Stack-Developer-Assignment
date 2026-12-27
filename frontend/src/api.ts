import type { ChatResponse, EvalPayload, HealthStatus, Suggestion } from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    return data.message || data.detail?.message || data.detail || `HTTP ${res.status}`;
  } catch {
    return `Request failed (HTTP ${res.status})`;
  }
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function sendChat(question: string, conversationId: string): Promise<ChatResponse> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function resetChat(conversationId: string): Promise<void> {
  await fetch("/api/chat/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId }),
  });
}

export async function fetchSuggestions(): Promise<Suggestion[]> {
  const res = await fetch("/api/suggestions");
  if (!res.ok) return [];
  const data = await res.json();
  return data.suggestions || [];
}

export async function fetchEval(): Promise<EvalPayload> {
  const res = await fetch("/api/eval");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
