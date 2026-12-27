"""End-to-end grounded RAG orchestrator: rewrite -> two-pool retrieve -> gate -> generate -> verify."""

from __future__ import annotations

import logging
import time
import uuid

from app.config import settings
from app.generation.llm_client import LLMClient, LLMError, RateLimitError
from app.generation.memory import ConversationMemory
from app.generation.prompts import SYSTEM_PROMPT, build_generation_prompt
from app.generation.rewriter import rewrite_query
from app.generation.verifier import (
    parse_llm_json,
    validate_and_build_citations,
    verify_numbers_in_answer,
)
from app.retrieval.hybrid import RetrievedChunk, two_pool_search
from app.retrieval.indexer import RetrievalIndex
from app.schemas import ChatResponse, Citation, StageLatencies, TokenUsage

logger = logging.getLogger(__name__)


def _fallback_citations(hits: list[RetrievedChunk], limit: int = 3) -> list[Citation]:
    out: list[Citation] = []
    for rc in hits[:limit]:
        c = rc.chunk
        out.append(
            Citation(
                chunk_id=c.chunk_id,
                document=c.document,
                document_title=c.document_title,
                section_number=c.section_number,
                section_title=c.section_title,
                block_type=c.block_type,
                page_start=c.page_start,
                page_end=c.page_end,
                text=c.text,
                malformed_values=list(c.malformed_values),
                retrieval_relevance=round(rc.dense_score, 4) if rc.dense_score is not None else None,
            )
        )
    return out


class RAGService:
    """Stateless-per-request orchestrator with bounded TTL conversation memory."""

    def __init__(
        self,
        policy_index: RetrievalIndex,
        faq_index: RetrievalIndex,
        llm: LLMClient,
        *,
        memory: ConversationMemory | None = None,
        policy_pool_k: int | None = None,
        faq_pool_k: int | None = None,
        relevance_threshold: float | None = None,
        rewrite_enabled: bool | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.policy_index = policy_index
        self.faq_index = faq_index
        self.llm = llm
        self.memory = memory or ConversationMemory(
            max_turns=settings.memory_max_turns,
            ttl_seconds=settings.memory_ttl_seconds,
        )
        self.policy_pool_k = policy_pool_k if policy_pool_k is not None else settings.policy_pool_k
        self.faq_pool_k = faq_pool_k if faq_pool_k is not None else settings.faq_pool_k
        self.relevance_threshold = (
            relevance_threshold if relevance_threshold is not None else settings.relevance_threshold
        )
        self.rewrite_enabled = rewrite_enabled if rewrite_enabled is not None else settings.rewrite_enabled
        self.max_retries = max_retries if max_retries is not None else settings.llm_max_retries

    def answer_query(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        history_override: list[dict[str, str]] | None = None,
        strict_raise_on_rate_limit: bool = False,
        save_memory: bool = True,
    ) -> ChatResponse:
        """Process one user turn with full logging, verification, single retry, and safe fallback."""
        t_start = time.perf_counter()
        cid = conversation_id or str(uuid.uuid4())
        history = history_override if history_override is not None else self.memory.get(cid)
        lat = StageLatencies()
        in_tok = 0
        out_tok = 0

        # 1. Optional query rewrite (Hinglish/Marathi, typos, follow-ups) BEFORE retrieval & gate.
        t0 = time.perf_counter()
        if self.rewrite_enabled:
            rewritten, did_rewrite, r_in, r_out = rewrite_query(
                question,
                history,
                self.llm,
                strict_raise_on_rate_limit=strict_raise_on_rate_limit,
            )
            in_tok += r_in
            out_tok += r_out
        else:
            rewritten, did_rewrite = question, False
        lat.rewrite_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Two-pool hybrid retrieval (policy/table/ops + up to 2 FAQ chunks).
        t0 = time.perf_counter()
        policy_hits, faq_hits, top_dense_sim = two_pool_search(
            self.policy_index,
            self.faq_index,
            rewritten,
            k_policy=self.policy_pool_k,
            k_faq=self.faq_pool_k,
            mode="hybrid",
        )
        lat.retrieve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        all_hits = policy_hits + faq_hits
        retrieved_by_id = {rc.chunk.chunk_id: rc for rc in all_hits}

        # 3. Low relevance gate (blocks only clearly off-topic queries; 0 LLM calls).
        if top_dense_sim < self.relevance_threshold:
            lat.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            resp = ChatResponse(
                status="not_found",
                answer=(
                    "I could not find relevant information for this question in the FinBase "
                    "knowledge base. Please ask about FinBase fixed deposits, UPI/payments, "
                    "credit cards, digital savings accounts, personal loans, or KYC/security."
                ),
                citations=[],
                conversation_id=cid,
                original_query=question,
                rewritten_query=rewritten,
                did_rewrite=did_rewrite,
                retrieval_relevance=round(top_dense_sim, 4),
                gate_passed=False,
                latencies=lat,
                tokens=TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
                model=self.llm.model_name,
            )
            if save_memory:
                self.memory.append(cid, question, resp.answer)
            return resp

        # 4. Generate + verify (retry once on JSON, citation, or number verification failure).
        retry_feedback = ""
        retries_used = 0
        last_errors: list[str] = []
        last_raw = ""
        t_gen_total = 0.0
        t_ver_total = 0.0

        for attempt in range(self.max_retries + 1):
            prompt = build_generation_prompt(
                question,
                rewritten,
                policy_hits,
                faq_hits,
                retry_feedback=retry_feedback,
            )
            tg0 = time.perf_counter()
            try:
                llm_resp = self.llm.generate(
                    prompt,
                    system_prompt=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                )
            except RateLimitError as exc:
                t_gen_total += (time.perf_counter() - tg0) * 1000.0
                if strict_raise_on_rate_limit:
                    raise
                lat.generate_ms = round(t_gen_total, 2)
                lat.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._safe_fallback(
                    cid,
                    question,
                    rewritten,
                    did_rewrite,
                    top_dense_sim,
                    policy_hits,
                    lat,
                    TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
                    notice=f"Rate limit reached ({exc}). Showing the most relevant retrieved passages below.",
                    errors=[str(exc)],
                    retries=retries_used,
                )
            except LLMError as exc:
                t_gen_total += (time.perf_counter() - tg0) * 1000.0
                lat.generate_ms = round(t_gen_total, 2)
                lat.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._safe_fallback(
                    cid,
                    question,
                    rewritten,
                    did_rewrite,
                    top_dense_sim,
                    policy_hits,
                    lat,
                    TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
                    notice="The language model is temporarily unavailable. Showing the most relevant retrieved passages below.",
                    errors=[str(exc)],
                    retries=retries_used,
                )

            t_gen_total += (time.perf_counter() - tg0) * 1000.0
            in_tok += llm_resp.input_tokens
            out_tok += llm_resp.output_tokens
            last_raw = llm_resp.text

            tv0 = time.perf_counter()
            errors: list[str] = []
            try:
                status, answer, cited_ids = parse_llm_json(last_raw)
            except (ValueError, TypeError) as exc:
                errors.append(f"Invalid JSON structure: {exc}")
                status, answer, cited_ids = "not_found", "", []
            else:
                citations, rejected_ids = validate_and_build_citations(cited_ids, retrieved_by_id)
                if rejected_ids:
                    errors.append(f"Rejected unknown chunk_ids not in retrieved context: {', '.join(rejected_ids)}")
                cited_chunks = [retrieved_by_id[c.chunk_id].chunk for c in citations]
                if status in {"answered", "not_offered", "conflict"} and not citations:
                    errors.append(f"Status '{status}' requires at least one valid citation.")
                if status == "not_found":
                    citations = []
                elif status in {"answered", "conflict"}:
                    errors.extend(verify_numbers_in_answer(answer, cited_chunks, question, rewritten))
            t_ver_total += (time.perf_counter() - tv0) * 1000.0

            if not errors:
                lat.generate_ms = round(t_gen_total, 2)
                lat.verify_ms = round(t_ver_total, 2)
                lat.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                resp = ChatResponse(
                    status=status,
                    answer=answer,
                    citations=citations,
                    conversation_id=cid,
                    original_query=question,
                    rewritten_query=rewritten,
                    did_rewrite=did_rewrite,
                    retrieval_relevance=round(top_dense_sim, 4),
                    gate_passed=True,
                    fallback_used=False,
                    retries=retries_used,
                    latencies=lat,
                    tokens=TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
                    model=self.llm.model_name,
                )
                if save_memory:
                    self.memory.append(cid, question, resp.answer)
                logger.info(
                    "chat_ok | orig=%r | rew=%r | status=%s | cites=%d | in=%d out=%d | total=%.1fms",
                    question[:80],
                    rewritten[:80],
                    resp.status,
                    len(resp.citations),
                    in_tok,
                    out_tok,
                    lat.total_ms,
                )
                return resp

            last_errors = errors
            retry_feedback = "\n".join(f"- {e}" for e in errors)
            if attempt < self.max_retries:
                retries_used += 1

        lat.generate_ms = round(t_gen_total, 2)
        lat.verify_ms = round(t_ver_total, 2)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return self._safe_fallback(
            cid,
            question,
            rewritten,
            did_rewrite,
            top_dense_sim,
            policy_hits,
            lat,
            TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
            notice="Generated response could not pass citation/number verification. Showing the most relevant source passages below.",
            errors=last_errors,
            retries=retries_used,
        )

    def _safe_fallback(
        self,
        cid: str,
        question: str,
        rewritten: str,
        did_rewrite: bool,
        top_dense_sim: float,
        policy_hits: list[RetrievedChunk],
        lat: StageLatencies,
        tokens: TokenUsage,
        *,
        notice: str,
        errors: list[str],
        retries: int,
    ) -> ChatResponse:
        return ChatResponse(
            status="not_found",
            answer=notice,
            citations=_fallback_citations(policy_hits, limit=3),
            conversation_id=cid,
            original_query=question,
            rewritten_query=rewritten,
            did_rewrite=did_rewrite,
            retrieval_relevance=round(top_dense_sim, 4),
            gate_passed=True,
            fallback_used=True,
            notice=notice,
            verification_errors=errors,
            retries=retries,
            latencies=lat,
            tokens=tokens,
            model=self.llm.model_name,
        )
