"""Pydantic v2 data models shared across ingestion, retrieval, and API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BlockType = Literal["policy", "table", "faq", "ops"]
ChunkStrategy = Literal["structured", "baseline"]
ChatStatus = Literal["answered", "not_offered", "not_found", "conflict", "clarify"]


class DocumentMeta(BaseModel):
    """Metadata extracted from page 1 of a policy PDF (never from the TOC)."""

    file_name: str
    title: str
    category: str
    document_code: str = ""
    effective_date: str = ""
    issuing_authority: str = ""
    classification: str = ""
    body_sections: list[str] = Field(default_factory=list)


class ParsedBlock(BaseModel):
    """A contiguous logical block extracted from a PDF body."""

    doc_meta: DocumentMeta
    section_number: str
    section_title: str
    parent_section: str = ""
    block_type: BlockType
    page_start: int
    page_end: int
    text: str
    clause_codes: list[str] = Field(default_factory=list)
    table_headers: list[str] = Field(default_factory=list)
    table_rows: list[list[str]] = Field(default_factory=list)
    table_continued_from_prev_page: bool = False
    faq_id: str | None = None
    malformed_values: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """A single indexable chunk written to data/processed/chunks.jsonl."""

    chunk_id: str
    document: str
    document_title: str
    category: str
    document_code: str = ""
    effective_date: str = ""
    section_number: str
    section_title: str
    block_type: BlockType
    page_start: int
    page_end: int
    clause_codes: list[str] = Field(default_factory=list)
    text: str
    embed_text: str
    token_count: int
    table_headers: list[str] = Field(default_factory=list)
    table_continued_from_prev_page: bool = False
    malformed_values: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    duplicate_count: int = 1
    strategy: ChunkStrategy = "structured"


class Citation(BaseModel):
    """Server-built citation derived strictly from chunk metadata (never LLM text)."""

    chunk_id: str
    document: str
    document_title: str
    section_number: str
    section_title: str
    block_type: BlockType
    page_start: int
    page_end: int
    text: str
    malformed_values: list[str] = Field(default_factory=list)
    retrieval_relevance: float | None = None


class StageLatencies(BaseModel):
    """Per-stage wall-clock latencies in milliseconds."""

    rewrite_ms: float = 0.0
    retrieve_ms: float = 0.0
    generate_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    """LLM token usage counters for observability."""

    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    """Structured API/service response for a single user turn."""

    status: ChatStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    conversation_id: str
    original_query: str
    rewritten_query: str
    did_rewrite: bool = False
    retrieval_relevance: float | None = None
    gate_passed: bool = True
    fallback_used: bool = False
    notice: str | None = None
    verification_errors: list[str] = Field(default_factory=list)
    retries: int = 0
    latencies: StageLatencies = Field(default_factory=StageLatencies)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""

