"""Build the persisted two-pool ChromaDB + BM25 index (used at Docker image build time)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.retrieval.indexer import build_index, get_embedder, load_chunks_jsonl  # noqa: E402


def main() -> None:
    chunks_path = settings.processed_dir / "chunks.jsonl"
    chunks = load_chunks_jsonl(chunks_path)
    policy_chunks = [c for c in chunks if c.block_type != "faq"]
    faq_chunks = [c for c in chunks if c.block_type == "faq"]

    embedder = get_embedder()
    build_index("dedup_no_faq", policy_chunks, embedder, rebuild=True)
    build_index("dedup_faq_only", faq_chunks, embedder, rebuild=True)
    print(f"Built index: policy/table/ops={len(policy_chunks)}, faq={len(faq_chunks)} -> {settings.vector_store_dir}")


if __name__ == "__main__":
    main()
