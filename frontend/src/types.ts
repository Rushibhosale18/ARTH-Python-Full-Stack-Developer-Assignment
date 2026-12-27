export type ChatStatus =
  | "answered"
  | "not_offered"
  | "not_found"
  | "conflict"
  | "clarify";

export interface Citation {
  chunk_id: string;
  document: string;
  document_title: string;
  section_number: string;
  section_title: string;
  block_type: "policy" | "table" | "faq" | "ops";
  page_start: number;
  page_end: number;
  text: string;
  malformed_values: string[];
  retrieval_relevance: number | null;
}

export interface ChatResponse {
  status: ChatStatus;
  answer: string;
  citations: Citation[];
  conversation_id: string;
  original_query: string;
  rewritten_query: string;
  did_rewrite: boolean;
  retrieval_relevance: number | null;
  gate_passed: boolean;
  fallback_used: boolean;
  notice: string | null;
  latencies: {
    rewrite_ms: number;
    retrieve_ms: number;
    generate_ms: number;
    verify_ms: number;
    total_ms: number;
  };
  tokens: {
    input_tokens: number;
    output_tokens: number;
  };
  model: string;
}

export interface Suggestion {
  category: string;
  question: string;
}

export interface EvalSummary {
  model?: string;
  split?: string;
  total_questions?: number;
  answer_correctness?: number;
  status_accuracy?: number;
  groundedness_deterministic?: number;
  citation_hit_accuracy?: number;
  citation_all_accuracy?: number;
  abstention_accuracy?: number;
  false_abstention_rate?: number;
  latency_p50_ms?: number;
  latency_p95_ms?: number;
  avg_tokens_per_q?: number;
}

export interface RetrievalRow {
  config: string;
  k_total: number;
  ev_hit: number;
  ev_all: number;
  ev_rec: number;
  ev_mrr: number;
  sec_all: number | null;
  sec_multi_all: number | null;
  p50_ms: number;
}

export interface EvalPayload {
  retrieval_dev?: RetrievalRow[];
  generation_dev?: { summary: EvalSummary; records: Array<Record<string, unknown>> };
  generation_test_v2?: { summary: EvalSummary; records: Array<Record<string, unknown>> };
}
