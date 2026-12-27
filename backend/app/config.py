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
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")


settings = Settings()
