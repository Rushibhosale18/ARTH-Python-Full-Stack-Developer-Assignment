"""FastAPI endpoint tests using FakeLLMClient (zero real LLM calls)."""

from __future__ import annotations

import json

from app.generation.llm_client import FakeLLMClient
from app.generation.service import RAGService
from app.main import create_app
from app.retrieval.hybrid import RetrievedChunk
from app.schemas import Chunk
from fastapi.testclient import TestClient


def _sample_chunk(cid: str = "sample_5_s6.2_policy_001") -> Chunk:
    return Chunk(
        chunk_id=cid,
        document="sample_5.pdf",
        document_title="FinBase Personal Loans Master Policy",
        category="personal_loans",
        section_number="6.2",
        section_title="Foreclosure Charges & Rules",
        block_type="policy",
        page_start=3,
        page_end=3,
        text="Foreclosure charge is 3% before 24 months and 1.5% after 24 months.",
        embed_text="Foreclosure charge is 3% before 24 months and 1.5% after 24 months.",
        token_count=30,
    )


def _make_test_client(monkeypatch, responses: list[str], rate_limit: int = 30) -> TestClient:
    import app.generation.service as svc

    chunk = _sample_chunk()

    def fake_tp(p_idx, f_idx, query, **kwargs):
        return [RetrievedChunk(chunk, 0.88, dense_score=0.88)], [], 0.88

    monkeypatch.setattr(svc, "two_pool_search", fake_tp)

    class _FakeIdx:
        def __init__(self, items: list[Chunk]) -> None:
            self.chunks = items

    app = create_app(skip_lifespan_init=True, rate_limit_per_min=rate_limit)
    llm = FakeLLMClient(responses)
    app.state.chunks_by_id = {chunk.chunk_id: chunk}
    app.state.llm_configured = True
    fake_idx = _FakeIdx([chunk])
    app.state.rag_service = RAGService(fake_idx, fake_idx, llm, rewrite_enabled=False)  # type: ignore[arg-type]
    return TestClient(app)


def test_health_endpoint(monkeypatch) -> None:
    client = _make_test_client(monkeypatch, [])
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["index_ready"] is True
    assert body["model"] == "fake-llm"


def test_chat_answered_and_sources_lookup(monkeypatch) -> None:
    reply = json.dumps({
        "status": "answered",
        "answer": "Foreclosure charge is 3% before 24 months.",
        "citations": ["sample_5_s6.2_policy_001"],
    })
    client = _make_test_client(monkeypatch, [reply])
    res = client.post("/api/chat", json={"question": "What is the foreclosure charge?", "conversation_id": "conv-1"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["section_number"] == "6.2"
    assert body["conversation_id"] == "conv-1"

    src_res = client.get("/api/sources/sample_5_s6.2_policy_001")
    assert src_res.status_code == 200
    assert src_res.json()["document"] == "sample_5.pdf"

    miss_res = client.get("/api/sources/does_not_exist")
    assert miss_res.status_code == 404


def test_chat_validation_and_reset(monkeypatch) -> None:
    client = _make_test_client(monkeypatch, [])
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "   "}).status_code == 422
    assert client.post("/api/chat", json={"question": "a" * 1001}).status_code == 422

    r = client.post("/api/chat/reset", json={"conversation_id": "conv-1"})
    assert r.status_code == 200
    assert r.json()["status"] == "reset"


def test_chat_rate_limit_returns_429(monkeypatch) -> None:
    reply = json.dumps({"status": "answered", "answer": "3%.", "citations": ["sample_5_s6.2_policy_001"]})
    client = _make_test_client(monkeypatch, [reply, reply, reply], rate_limit=2)
    assert client.post("/api/chat", json={"question": "q1"}).status_code == 200
    assert client.post("/api/chat", json={"question": "q2"}).status_code == 200
    r3 = client.post("/api/chat", json={"question": "q3"})
    assert r3.status_code == 429
    assert r3.json()["error"] == "rate_limit_exceeded"


def test_eval_and_suggestions_endpoints(monkeypatch) -> None:
    client = _make_test_client(monkeypatch, [])
    sug = client.get("/api/suggestions")
    assert sug.status_code == 200
    assert len(sug.json()["suggestions"]) >= 6

    ev = client.get("/api/eval")
    assert ev.status_code == 200
    data = ev.json()
    assert "retrieval_dev" in data
    assert "generation_test_v2" in data
