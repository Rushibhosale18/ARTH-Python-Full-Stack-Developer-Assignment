"""Deterministic unit tests for Phase 3 grounded generation (NO real LLM calls)."""

from __future__ import annotations

import json
import time

from app.generation.llm_client import FakeLLMClient, RateLimitError
from app.generation.memory import ConversationMemory
from app.generation.prompts import format_context, strip_faq_section_refs
from app.generation.rewriter import needs_rewrite, rewrite_query
from app.generation.service import RAGService
from app.generation.verifier import (
    normalize_number_token,
    parse_llm_json,
    validate_and_build_citations,
    verify_numbers_in_answer,
)
from app.retrieval.hybrid import RetrievedChunk
from app.schemas import Chunk


def _mk(
    cid: str,
    text: str,
    *,
    doc: str = "sample_5.pdf",
    sec: str = "6.2",
    btype: str = "policy",
    malformed: list[str] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=cid,
        document=doc,
        document_title="Test Policy",
        category="personal_loans",
        section_number=sec,
        section_title="Test Section",
        block_type=btype,  # type: ignore[arg-type]
        page_start=3,
        page_end=3,
        text=text,
        embed_text=text,
        token_count=40,
        malformed_values=malformed or [],
    )


def test_strip_faq_section_refs_removes_wrong_sections() -> None:
    faq_txt = (
        "Q001: Foreclosure charge?\n"
        "According to FinBase Personal Loan Policy Section 4.2, charge is 3% plus 18% GST. "
        "[Reference Policy Section: Clause PL-REG-001]."
    )
    cleaned = strip_faq_section_refs(faq_txt)
    assert "Section 4.2" not in cleaned
    assert "[Reference" not in cleaned
    assert "3% plus 18% GST" in cleaned

    faq2 = "As per Section 4.1, part-prepay up to 25% after 6 EMIs. detailed in Section 3."
    c2 = strip_faq_section_refs(faq2)
    assert "Section 4.1" not in c2
    assert "Section 3" not in c2
    assert "25%" in c2 and "6 EMIs" in c2


def test_format_context_flags_malformed_and_strips_faq_refs() -> None:
    pol = RetrievedChunk(
        _mk("p1", "Loan Cancellation / Reversal Fee: ₹1,00,0", sec="21", btype="table", malformed=["₹1,00,0"]),
        score=0.8,
        dense_score=0.8,
    )
    faq = RetrievedChunk(
        _mk("f1", "Under Section 4.2, foreclosure is 3% + 18% GST.", sec="23", btype="faq"),
        score=0.7,
        dense_score=0.7,
    )
    ctx = format_context([pol], [faq])
    assert "MALFORMED_SOURCE_VALUES: ₹1,00,0" in ctx
    assert "AUTHORITATIVE POLICY / TABLE / OPS" in ctx
    assert "SUPPLEMENTARY FAQ" in ctx
    assert "Section 4.2" not in ctx
    assert "Section 23" in ctx


def test_citation_validation_rejects_hallucinated_ids() -> None:
    c1 = _mk("real_1", "Foreclosure charge is 3%.")
    valid, rejected = validate_and_build_citations(
        ["real_1", "fake_999", "real_1"],
        {"real_1": RetrievedChunk(c1, 0.85, dense_score=0.85)},
    )
    assert [c.chunk_id for c in valid] == ["real_1"]
    assert valid[0].section_number == "6.2"
    assert rejected == ["fake_999"]


def test_number_normalizer_handles_lakh_commas_and_preserves_malformed() -> None:
    assert normalize_number_token("₹1.2L") == "120000"
    assert normalize_number_token("₹1,20,000") == "120000"
    assert normalize_number_token("1.2 Lakhs") == "120000"
    assert normalize_number_token("3.00%") == "3%"
    assert normalize_number_token("T + 2") == "t+2"
    # Malformed values MUST NOT collide with valid repaired amounts!
    assert normalize_number_token("₹1,00,0") != normalize_number_token("₹1,000")
    assert normalize_number_token("₹5,00,0") != normalize_number_token("₹5,000")


def test_verifier_savings_slab_allows_user_amount_blocks_computed_interest() -> None:
    slab = _mk(
        "s4_2",
        "Up to ₹1,00,000: 3.50% p.a. Above ₹1,00,000 and up to ₹10,00,000: 6.00% p.a. Incremental balance above ₹1L.",
        doc="sample_4.pdf",
        sec="2",
        btype="table",
    )
    user_q = "How is interest calculated on a ₹5,00,000 savings balance?"

    ok_ans = "On a ₹5,00,000 balance, you earn 3.50% p.a. on the first ₹1,00,000 and 6.00% p.a. on the incremental balance above ₹1L."
    assert verify_numbers_in_answer(ok_ans, [slab], user_q) == []

    # Unsupported arithmetic: LLM invents ₹4,00,000? Wait: check ₹27,500 computed interest!
    bad_ans = "On a ₹5,00,000 balance, you earn ₹27,500 per year in interest (3.50% and 6.00%)."
    errs = verify_numbers_in_answer(bad_ans, [slab], user_q)
    assert errs and "₹27,500" in errs[0]


def test_verifier_fee_calculation_blocks_unsupported_arithmetic() -> None:
    fee = _mk(
        "s5_42",
        "Standard processing fee is 1.5% of the gross sanctioned loan amount, min ₹1,000, max ₹15,000, plus 18% GST.",
        doc="sample_5.pdf",
        sec="4.2",
    )
    user_q = "What is the processing fee on a ₹2,00,000 personal loan?"

    ok_ans = "For a ₹2,00,000 loan, the processing fee is 1.5% (min ₹1,000, max ₹15,000) plus 18% GST."
    assert verify_numbers_in_answer(ok_ans, [fee], user_q) == []

    bad_ans = "For a ₹2,00,000 loan, the processing fee is ₹3,000 plus ₹540 GST (total ₹3,540)."
    errs = verify_numbers_in_answer(bad_ans, [fee], user_q)
    assert errs and "₹3,000" in errs[0] and "₹3,540" in errs[0]


def test_rewriter_detects_hinglish_followup_and_rejects_invented_numbers() -> None:
    assert needs_rewrite("loan band karaycha aahe 18 mahinyat, kiti charge?", [])
    assert needs_rewrite("And after 26 months?", [{"role": "user", "content": "foreclosure in 18 months?"}])
    assert not needs_rewrite("What is the minimum fixed deposit amount?", [])

    # Reject rewrite that injects a new number (12%)
    bad_llm = FakeLLMClient(["What is the 12% fixed deposit rate?"])
    rew, did, _, _ = rewrite_query("fd rate kya hai?", [], bad_llm)
    assert not did
    assert rew == "fd rate kya hai?"

    # Accept clean translation preserving user numbers ("28 hazar" -> "28000", "730" -> "730")
    good_llm = FakeLLMClient(["My salary is 28000 and credit score is 730, am I eligible for a personal loan?"])
    rew2, did2, _, _ = rewrite_query("meri salary 28 hazar hai aur cibil 730 hai", [], good_llm)
    assert did2
    assert "28000" in rew2 and "730" in rew2


def test_parse_llm_json_handles_code_fence() -> None:
    raw = '```json\n{"status":"answered","answer":"3%","citations":["c1"]}\n```'
    status, ans, cites = parse_llm_json(raw)
    assert status == "answered" and ans == "3%" and cites == ["c1"]


def test_memory_bounds_turns_and_ttl() -> None:
    mem = ConversationMemory(max_turns=2, ttl_seconds=0.05)
    mem.append("c1", "q1", "a1")
    mem.append("c1", "q2", "a2")
    mem.append("c1", "q3", "a3")
    hist = mem.get("c1")
    assert len(hist) == 4  # last 2 turns = 4 messages
    assert hist[0]["content"] == "q2"
    time.sleep(0.08)
    assert mem.get("c1") == []


def test_service_retries_once_on_unsupported_number_then_succeeds(monkeypatch) -> None:
    import app.generation.service as svc

    c_pol = _mk("s5_s6.2", "Foreclosure charge is 3% before 24 months and 1.5% after 24 months.")
    c_tbl = _mk("s5_s21", "Foreclosure Charge (< 24 Months): 3.0% | 18% GST Extra", sec="21", btype="table")

    def fake_tp(p_idx, f_idx, query, **kwargs):
        return [RetrievedChunk(c_pol, 0.85, dense_score=0.85), RetrievedChunk(c_tbl, 0.80, dense_score=0.80)], [], 0.85

    monkeypatch.setattr(svc, "two_pool_search", fake_tp)

    llm = FakeLLMClient([
        json.dumps({"status": "answered", "answer": "You pay ₹9,999 (3% + 18% GST).", "citations": ["s5_s6.2", "s5_s21"]}),
        json.dumps({"status": "answered", "answer": "You pay 3% of principal plus 18% GST before 24 months.", "citations": ["s5_s6.2", "s5_s21"]}),
    ])
    service = RAGService(None, None, llm, relevance_threshold=0.52, rewrite_enabled=False)  # type: ignore[arg-type]
    resp = service.answer_query("What is the foreclosure charge in 18 months?")
    assert resp.status == "answered"
    assert resp.retries == 1
    assert not resp.fallback_used
    assert len(resp.citations) == 2


def test_service_returns_safe_fallback_on_rate_limit(monkeypatch) -> None:
    import app.generation.service as svc

    c_pol = _mk("s5_s6.2", "Foreclosure charge is 3% before 24 months.")

    def fake_tp(p_idx, f_idx, query, **kwargs):
        return [RetrievedChunk(c_pol, 0.85, dense_score=0.85)], [], 0.85

    monkeypatch.setattr(svc, "two_pool_search", fake_tp)
    llm = FakeLLMClient([RateLimitError("429 quota exceeded")])  # type: ignore[list-item]
    service = RAGService(None, None, llm, relevance_threshold=0.52, rewrite_enabled=False)  # type: ignore[arg-type]
    resp = service.answer_query("Foreclosure charge?")
    assert resp.fallback_used is True
    assert resp.notice is not None and "Rate limit" in resp.notice
    assert len(resp.citations) == 1


def test_service_gate_blocks_off_topic_without_calling_llm(monkeypatch) -> None:
    import app.generation.service as svc

    def fake_tp(p_idx, f_idx, query, **kwargs):
        return [], [], 0.42

    monkeypatch.setattr(svc, "two_pool_search", fake_tp)
    llm = FakeLLMClient([])
    service = RAGService(None, None, llm, relevance_threshold=0.52, rewrite_enabled=False)  # type: ignore[arg-type]
    resp = service.answer_query("What is the weather in Mumbai?")
    assert resp.status == "not_found"
    assert resp.gate_passed is False
    assert resp.citations == []
    assert llm.calls == []


def test_real_chunks_surface_all_known_conflicts_and_malformed_flags() -> None:
    from app.config import settings
    from app.retrieval.indexer import load_chunks_jsonl

    chunks = load_chunks_jsonl(settings.processed_dir / "chunks.jsonl")
    by_id = {c.chunk_id: c for c in chunks}

    # 1. Malformed source values flagged cleanly in context
    ctx_mal = format_context(
        [
            RetrievedChunk(by_id["sample_5_s21_table_001"], 0.8),
            RetrievedChunk(by_id["sample_4_s4_table_001"], 0.8),
        ],
        [],
    )
    assert "MALFORMED_SOURCE_VALUES: ₹1,00,0" in ctx_mal
    assert "MALFORMED_SOURCE_VALUES: ₹5,00,0" in ctx_mal

    # 2. All 4 real conflicts intact across policy/table/FAQ pools
    s2_pol = by_id["sample_2_s2_policy_001"].text
    s2_tbl = by_id["sample_2_s21_table_001"].text
    assert "T+2 business days" in s2_pol and "T + 1 Day" in s2_tbl and "T + 5 Days" in s2_tbl

    s3_pol = by_id["sample_3_s1.2_policy_001"].text
    s3_faq = by_id["sample_3_s23_faq_002"].text
    assert "preceding membership year" in s3_pol and "previous calendar year" in s3_faq

    s5_tbl = by_id["sample_5_s3_table_001"].text
    s5_faq = by_id["sample_5_s23_faq_009"].text
    assert "12, 18, 24" in s5_tbl and "18" not in s5_faq.split("offers tenure options of")[1]

    s5_42 = by_id["sample_5_s4.2_policy_001"].text
    s5_21 = by_id["sample_5_s21_table_001"].text
    assert "₹150 to ₹400" in s5_42 and "₹150 - ₹350" in s5_21


def test_prompts_enforce_product_and_table_row_isolation() -> None:
    from app.generation.prompts import SYSTEM_PROMPT

    assert "PRODUCT & ROW ISOLATION" in SYSTEM_PROMPT
    assert "DIFFERENT product, card tier, account type, or loan slab" in SYSTEM_PROMPT
    assert "ONLY the exact row matching the transaction type" in SYSTEM_PROMPT


def test_gemini_client_retries_503_and_429_with_backoff() -> None:
    from types import SimpleNamespace

    from app.generation.llm_client import GeminiClient

    client = GeminiClient.__new__(GeminiClient)
    client.model_name = "gemini-3.5-flash-lite"
    client._cache_dir = None
    client._min_interval_s = 0.0
    client._thinking_budget = 0
    client._max_transient_retries = 2
    client._backoff_base_s = 0.0
    import threading

    client._lock = threading.Lock()
    client._last_call_ts = 0.0

    attempts = {"n": 0}

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return SimpleNamespace(
                text='{"status":"answered","answer":"ok","citations":[]}',
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
            )

    client._client = SimpleNamespace(models=FakeModels())
    resp = client.generate("hello")
    assert attempts["n"] == 2
    assert resp.text.startswith('{"status":"answered"')

    class Always429Models:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    client._client = SimpleNamespace(models=Always429Models())
    import pytest

    with pytest.raises(RateLimitError):
        client.generate("hello")
