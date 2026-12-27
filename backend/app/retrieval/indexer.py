"""Dense (fastembed + ChromaDB) and keyword (rank-bm25) index builder & loader.

No torch dependency: uses fastembed ONNX (`BAAI/bge-small-en-v1.5`, 384-dim) so the
entire index fits comfortably inside Render's 512 MB RAM free tier.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from app.config import settings
from app.schemas import Chunk

_BM25_TOKEN_RE = re.compile(r"₹\d[\d,\.]*l?|[a-z0-9]+\+\d+|[a-z0-9]+(?:\.[0-9]+)?%?", re.IGNORECASE)


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving amounts, %, T+2, codes, and abbreviations."""
    raw = _BM25_TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        norm = tok.replace(",", "")
        out.append(norm)
        # Also index bare digits without ₹ so "1000" matches "₹1,000".
        if norm.startswith("₹"):
            out.append(norm[1:])
    return out


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    """Load Chunk records from a JSONL file produced in Phase 1."""
    return [Chunk.model_validate_json(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class RetrievalIndex:
    """In-memory handle pairing a ChromaDB dense collection with a BM25Okapi index."""

    def __init__(
        self,
        name: str,
        chunks: list[Chunk],
        collection: chromadb.Collection,
        bm25: BM25Okapi,
        embedder: TextEmbedding,
    ) -> None:
        self.name = name
        self.chunks = chunks
        self.chunks_by_id: dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self.collection = collection
        self.bm25 = bm25
        self.embedder = embedder


def get_embedder(model_name: str | None = None) -> TextEmbedding:
    """Instantiate the fastembed ONNX embedding model."""
    return TextEmbedding(model_name=model_name or settings.embedding_model)


def build_index(
    name: str,
    chunks: list[Chunk],
    embedder: TextEmbedding,
    store_dir: Path | None = None,
    *,
    rebuild: bool = True,
    precomputed_embeddings: dict[str, list[float]] | None = None,
) -> RetrievalIndex:
    """Build (or load) a persistent ChromaDB collection + BM25 pickle for `chunks`."""
    base_dir = store_dir or settings.vector_store_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = base_dir / "chroma"
    bm25_path = base_dir / f"bm25_{name}.pkl"
    meta_path = base_dir / f"chunks_{name}.json"

    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection_name = f"finbase_{name}"

    existing_names = {c.name for c in client.list_collections()}
    if rebuild and collection_name in existing_names:
        client.delete_collection(collection_name)
        existing_names.discard(collection_name)

    if not rebuild and collection_name in existing_names and bm25_path.exists() and meta_path.exists():
        collection = client.get_collection(collection_name)
        with bm25_path.open("rb") as f:
            bm25 = pickle.load(f)
        saved_chunks = [Chunk.model_validate(d) for d in json.loads(meta_path.read_text(encoding="utf-8"))]
        return RetrievalIndex(name, saved_chunks, collection, bm25, embedder)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c.embed_text for c in chunks]
    if precomputed_embeddings is not None:
        missing = [t for t in dict.fromkeys(texts) if t not in precomputed_embeddings]
        if missing:
            for t, v in zip(missing, embedder.embed(missing, batch_size=32), strict=True):
                precomputed_embeddings[t] = v.tolist()
        vectors = [precomputed_embeddings[t] for t in texts]
    else:
        vectors = [v.tolist() for v in embedder.embed(texts, batch_size=32)]
    ids = [c.chunk_id for c in chunks]
    metadatas = [
        {
            "document": c.document,
            "category": c.category,
            "section_number": c.section_number,
            "block_type": c.block_type,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "duplicate_count": c.duplicate_count,
        }
        for c in chunks
    ]

    # Add in batches to keep ChromaDB writes snappy and memory-bounded.
    batch = 200
    for i in range(0, len(ids), batch):
        collection.add(
            ids=ids[i : i + batch],
            embeddings=vectors[i : i + batch],
            documents=texts[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )

    tokenized_corpus = [tokenize_bm25(c.embed_text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with bm25_path.open("wb") as f:
        pickle.dump(bm25, f)
    meta_path.write_text(
        json.dumps([c.model_dump() for c in chunks], ensure_ascii=False),
        encoding="utf-8",
    )

    return RetrievalIndex(name, chunks, collection, bm25, embedder)
