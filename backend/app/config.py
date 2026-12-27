"""Central configuration for the FinBase RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment with safe defaults."""

    data_dir: Path = REPO_ROOT / "backend" / "data"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    max_chunk_tokens: int = int(os.getenv("MAX_CHUNK_TOKENS", "512"))
    chunk_token_budget: int = int(os.getenv("CHUNK_TOKEN_BUDGET", "460"))
    chunking_strategy: str = os.getenv("CHUNKING_STRATEGY", "structured")
    dedup_enabled: bool = os.getenv("DEDUP_ENABLED", "true").lower() == "true"
    baseline_chunk_chars: int = int(os.getenv("BASELINE_CHUNK_CHARS", "700"))
    baseline_chunk_overlap: int = int(os.getenv("BASELINE_CHUNK_OVERLAP", "100"))
    vector_store_dir: Path = REPO_ROOT / "backend" / "vector_store"
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    policy_pool_k: int = int(os.getenv("POLICY_POOL_K", "8"))
    faq_pool_k: int = int(os.getenv("FAQ_POOL_K", "2"))
    rerank_enabled: bool = os.getenv("RERANK_ENABLED", "false").lower() == "true"
    rerank_model: str = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "15"))
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.52"))
    rewrite_enabled: bool = os.getenv("REWRITE_ENABLED", "true").lower() == "true"
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    llm_thinking_budget: int = int(os.getenv("LLM_THINKING_BUDGET", "0"))
    llm_min_interval_s: float = float(os.getenv("LLM_MIN_INTERVAL_S", "4.5"))
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "1"))
    llm_cache_dir: Path = REPO_ROOT / "data" / "cache" / "llm"
    memory_max_turns: int = int(os.getenv("MEMORY_MAX_TURNS", "6"))
    memory_ttl_seconds: int = int(os.getenv("MEMORY_TTL_SECONDS", "1800"))


settings = Settings()
