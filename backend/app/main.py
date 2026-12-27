"""FastAPI application entrypoint serving both API and built React frontend."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.middleware import InMemoryRateLimiter, request_logging_and_rate_limit
from app.api.routes import router
from app.config import REPO_ROOT, settings
from app.generation.llm_client import GeminiClient, LLMClient, LLMError, LLMResponse
from app.generation.service import RAGService
from app.retrieval.indexer import build_index, get_embedder, load_chunks_jsonl
from app.schemas import Chunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def _load_dotenv_safe() -> None:
    for p in (REPO_ROOT / ".env", REPO_ROOT / "backend" / ".env"):
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


class _UnconfiguredLLM:
    """Safe placeholder when GEMINI_API_KEY is absent; triggers source-only fallback."""

    model_name = "unconfigured"

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        raise LLMError("GEMINI_API_KEY is not configured on this server.")


def _init_runtime_state(app: FastAPI) -> None:
    _load_dotenv_safe()
    c_dedup = load_chunks_jsonl(settings.processed_dir / "chunks.jsonl")
    chunks_by_id: dict[str, Chunk] = {c.chunk_id: c for c in c_dedup}
    embedder = get_embedder()
    idx_pol = build_index(
        "dedup_no_faq",
        [c for c in c_dedup if c.block_type != "faq"],
        embedder,
        rebuild=False,
    )
    idx_faq = build_index(
        "dedup_faq_only",
        [c for c in c_dedup if c.block_type == "faq"],
        embedder,
        rebuild=False,
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("LLM_MODEL", settings.llm_model)
    llm: LLMClient
    if api_key:
        llm = GeminiClient(
            api_key=api_key,
            model_name=model_name,
            cache_dir=settings.llm_cache_dir,
            min_interval_s=float(os.getenv("LLM_MIN_INTERVAL_S", str(settings.llm_min_interval_s))),
            thinking_budget=int(os.getenv("LLM_THINKING_BUDGET", str(settings.llm_thinking_budget))),
        )
        llm_ok = True
    else:
        llm = _UnconfiguredLLM()
        llm_ok = False

    app.state.chunks_by_id = chunks_by_id
    app.state.llm_configured = llm_ok
    app.state.rag_service = RAGService(idx_pol, idx_faq, llm)


def create_app(*, skip_lifespan_init: bool = False, rate_limit_per_min: int = 30) -> FastAPI:
    """Create the FastAPI app (supports test injection via skip_lifespan_init=True)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not skip_lifespan_init and not hasattr(app.state, "rag_service"):
            _init_runtime_state(app)
        yield

    app = FastAPI(
        title="FinBase Customer Support Assistant API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    limiter = InMemoryRateLimiter(max_requests=rate_limit_per_min, window_seconds=60)

    @app.middleware("http")
    async def _mw(request: Request, call_next):
        return await request_logging_and_rate_limit(request, call_next, limiter)

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, _exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "message": "An unexpected server error occurred."},
        )

    app.include_router(router)

    # Serve built React SPA from frontend/dist when present (single public URL in prod).
    dist_dir: Path = REPO_ROOT / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            target = (dist_dir / full_path).resolve()
            if full_path and target.is_file() and str(target).startswith(str(dist_dir.resolve())):
                return FileResponse(target)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
