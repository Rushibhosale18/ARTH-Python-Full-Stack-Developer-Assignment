"""Shared pytest session fixtures so all 6 PDFs are parsed only once per test run."""

from __future__ import annotations

import pytest
from app.config import settings
from app.ingestion.chunker import chunk_blocks
from app.ingestion.dedup import deduplicate_chunks
from app.ingestion.pdf_parser import parse_pdf
from app.schemas import Chunk, DocumentMeta, ParsedBlock


@pytest.fixture(scope="session")
def parsed_corpus() -> dict[str, tuple[DocumentMeta, list[ParsedBlock]]]:
    """Parse every PDF once for the whole pytest session."""
    out: dict[str, tuple[DocumentMeta, list[ParsedBlock]]] = {}
    for pdf in sorted(settings.data_dir.glob("sample_*.pdf")):
        out[pdf.name] = parse_pdf(pdf)
    return out


@pytest.fixture(scope="session")
def pre_dedup_chunks(
    parsed_corpus: dict[str, tuple[DocumentMeta, list[ParsedBlock]]],
) -> dict[str, list[Chunk]]:
    """Structure-aware chunks per document BEFORE deduplication."""
    return {name: chunk_blocks(blocks) for name, (_, blocks) in parsed_corpus.items()}


@pytest.fixture(scope="session")
def post_dedup_chunks(
    pre_dedup_chunks: dict[str, list[Chunk]],
) -> dict[str, list[Chunk]]:
    """Structure-aware chunks per document AFTER deduplication."""
    return {name: deduplicate_chunks(chunks) for name, chunks in pre_dedup_chunks.items()}
