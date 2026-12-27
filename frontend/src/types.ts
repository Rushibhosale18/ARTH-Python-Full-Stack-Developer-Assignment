export type ChatStatus =
  | "answered"
  | "not_offered"
  | "not_found"
  | "conflict"
  | "clarify";

export interface HealthStatus {
  status: string;
  model: string;
  embedding_model: string;
  policy_chunks: number;
  faq_chunks: number;
  index_ready: boolean;
  llm_configured: boolean;
  rerank_enabled: boolean;
}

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
  n_answerable?: number;
  n_unanswerable?: number;
  answer_correctness?: number;
  status_accuracy?: number;
  groundedness_deterministic?: number;
  citation_hit_accuracy?: number;
  citation_all_accuracy?: number;
  abstention_accuracy?: number;
  false_abstention_rate?: number;
  fallback_count?: number;
  retry_count?: number;
  latency_p50_ms?: number;
  latency_p95_ms?: number;
  avg_tokens_per_q?: number;
  total_tokens?: number;
  wall_s?: number;
}

export interface RetrievalRow {
  config: string;
  k_total: number;
  k_policy: number | null;
  k_faq: number | null;
  n_answerable: number;
  ev_hit: number;
  ev_all: number;
  ev_rec: number;
  ev_prec: number;
  ev_mrr: number;
  sec_hit: number | null;
  sec_all: number | null;
  sec_multi_all: number | null;
  sec_rec: number | null;
  sec_prec: number | null;
  sec_mrr: number | null;
  p50_ms: number;
  p95_ms: number;
}

export interface GateCurveRow {
  threshold: number;
  ans_blocked: number;
  ans_total: number;
  in_domain_unans_blocked: number;
  in_domain_total: number;
  off_topic_unans_blocked: number;
  off_topic_total: number;
}

export interface EvalPayload {
  retrieval_dev?: RetrievalRow[];
  gate_curve_dev?: GateCurveRow[];
  generation_dev?: { summary: EvalSummary; records: Array<Record<string, unknown>> };
  generation_test_v2?: { summary: EvalSummary; records: Array<Record<string, unknown>> };
}
