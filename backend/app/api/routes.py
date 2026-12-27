"""FastAPI endpoint definitions for chat, reset, health, sources, suggestions, and eval."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import REPO_ROOT, settings
from app.schemas import ChatResponse

router = APIRouter(prefix="/api")

SUGGESTED_QUESTIONS: list[dict[str, str]] = [
    {"category": "Fixed Deposits", "question": "What FD rate does a senior citizen get for 1 year?"},
    {"category": "Fixed Deposits", "question": "What is the penalty for breaking an FD early?"},
    {"category": "UPI & Payments", "question": "My UPI payment failed but money was debited. When is it returned?"},
    {"category": "UPI & Payments", "question": "Can I cancel a completed UPI payment?"},
    {"category": "Credit Cards", "question": "When is the Luxe card annual fee waived?"},
    {"category": "Credit Cards", "question": "Does the Neo card have an annual fee and what cashback does it give?"},
    {"category": "Savings Account", "question": "How is interest calculated on a ₹5,00,000 savings balance?"},
    {"category": "Personal Loans", "question": "What is the foreclosure charge if I close my personal loan in 18 months?"},
    {"category": "KYC & Security", "question": "What do I need for Video KYC and when is it available?"},
    {"category": "Not Offered", "question": "Can I trade Bitcoin on FinBase?"},
    {"category": "Hinglish", "question": "loan band karaycha aahe 18 mahinyat, kiti charge?"},
    {"category": "Unanswerable", "question": "Does FinBase offer a 30-year home loan?"},
]


class ChatRequest(BaseModel):
    """Validated user chat request."""

    question: str = Field(..., min_length=1, max_length=1000, description="User question (1–1000 chars).")
    conversation_id: str | None = Field(default=None, max_length=64, description="Optional conversation ID.")


class ResetRequest(BaseModel):
    """Conversation reset payload."""

    conversation_id: str = Field(..., min_length=1, max_length=64)


class HealthResponse(BaseModel):
    """Typed health check response."""

    status: str
    model: str
    embedding_model: str
    policy_chunks: int
    faq_chunks: int
    index_ready: bool
    llm_configured: bool
    rerank_enabled: bool


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = request.app.state.rag_service
    policy_n = len(service.policy_index.chunks) if service.policy_index is not None else 0
    faq_n = len(service.faq_index.chunks) if service.faq_index is not None else 0
    return HealthResponse(
        status="ok",
        model=service.llm.model_name,
        embedding_model=settings.embedding_model,
        policy_chunks=policy_n,
        faq_chunks=faq_n,
        index_ready=policy_n > 0 and faq_n > 0,
        llm_configured=bool(getattr(request.app.state, "llm_configured", False)),
        rerank_enabled=settings.rerank_enabled,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")
    service = request.app.state.rag_service
    return service.answer_query(q, conversation_id=payload.conversation_id)


@router.post("/chat/reset")
def reset_chat(payload: ResetRequest, request: Request) -> dict[str, str]:
    service = request.app.state.rag_service
    service.memory.reset(payload.conversation_id)
    return {"status": "reset", "conversation_id": payload.conversation_id}


@router.get("/sources/{chunk_id}")
def get_source(chunk_id: str, request: Request) -> dict[str, Any]:
    chunks_by_id: dict[str, Any] = request.app.state.chunks_by_id
    chunk = chunks_by_id.get(chunk_id)
    if chunk is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "source_not_found", "message": f"Unknown chunk_id: {chunk_id}"},
        )
    return chunk.model_dump()


@router.get("/suggestions")
def suggestions() -> dict[str, list[dict[str, str]]]:
    return {"suggestions": SUGGESTED_QUESTIONS}


@router.get("/eval")
def eval_results() -> dict[str, Any]:
    eval_dir = REPO_ROOT / "data" / "eval"
    out: dict[str, Any] = {}

    ret_v2 = eval_dir / "retrieval_results_v2_dev.json"
    if ret_v2.exists():
        raw = json.loads(ret_v2.read_text(encoding="utf-8"))
        out["retrieval_dev"] = [v["summary"] for v in raw.get("ablations", {}).values()]
        out["gate_curve_dev"] = raw.get("gate_curve_dev", [])

    for key, fname in [
        ("generation_dev", "generation_results_dev.json"),
        ("generation_test_v2", "generation_results_test_v2.json"),
    ]:
        fpath = eval_dir / fname
        if fpath.exists():
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            out[key] = {
                "summary": raw.get("summary", {}),
                "records": raw.get("records", []),
            }
    return out
