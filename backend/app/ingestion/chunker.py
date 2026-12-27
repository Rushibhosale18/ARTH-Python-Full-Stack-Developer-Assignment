"""Structure-aware chunking + naive fixed-size baseline (700 chars / 100 overlap).

Guarantees:
- Every chunk's embedding text is prefixed with `"document_title > Section X: title"`.
- No structured chunk exceeds `settings.max_chunk_tokens` (512 tokens for
  BAAI/bge-small-en-v1.5), enforced with a real BERT WordPiece tokenizer.
- One FAQ Q&A pair per chunk (split only if > budget).
- Tables keep complete row sentences with column headers intact.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

from tokenizers import Tokenizer

from app.config import settings
from app.ingestion.pdf_parser import extract_plain_pages, find_malformed_currency
from app.schemas import Chunk, DocumentMeta, ParsedBlock


@functools.lru_cache(maxsize=1)
def load_tokenizer() -> tuple[object | None, str]:
    """Load BGE tokenizer from local fastembed/HF cache, else BERT WordPiece fallback.

    Supports both tokenizers 0.x (`tok.encode`) and 1.0+ (`tok.compile().encode`),
    with padding and truncation disabled so true token counts above 128/512 are measured.
    """
    import tempfile

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    fastembed_cache = Path(tempfile.gettempdir()) / "fastembed_cache"
    candidates = [
        ("BAAI/bge-small-en-v1.5 (fastembed cache)", fastembed_cache, "*bge-small-en-v1.5*"),
        ("BAAI/bge-small-en-v1.5 (hf cache)", hf_hub / "models--BAAI--bge-small-en-v1.5", "*"),
        (
            "sentence-transformers/all-MiniLM-L6-v2 (same bert-base-uncased WordPiece vocab)",
            hf_hub / "models--sentence-transformers--all-MiniLM-L6-v2",
            "*",
        ),
    ]
    for label, root, glob_pat in candidates:
        if not root.exists():
            continue
        tok_files = sorted(
            p for p in root.rglob("tokenizer.json") if glob_pat == "*" or glob_pat.strip("*") in str(p).lower()
        )
        if tok_files:
            tok = Tokenizer.from_file(str(tok_files[-1]))
            if hasattr(tok, "no_padding"):
                tok.no_padding()
            elif hasattr(tok, "padding"):
                tok.padding = None
            if hasattr(tok, "no_truncation"):
                tok.no_truncation()
            elif hasattr(tok, "truncation"):
                tok.truncation = None
            compiled = tok.compile() if hasattr(tok, "compile") and not hasattr(tok, "encode") else tok
            return compiled, label
    return None, "fallback-char-word-estimate"


def count_tokens(text: str) -> int:
    """Count tokens using the loaded WordPiece tokenizer (or conservative fallback)."""
    tok, _ = load_tokenizer()
    if tok is not None:
        enc = tok.encode(text)
        return len(enc.ids)
    # Conservative upper-bound estimate when no local tokenizer.json is present.
    return max(int(len(text.split()) * 1.5), len(text) // 3)


def make_embed_text(doc_title: str, sec_num: str, sec_title: str, text: str) -> str:
    """Build embedding input with `"document > section"` context prefix."""
    return f"{doc_title} > Section {sec_num}: {sec_title}\n{text}"


def _split_long_lines(
    lines: list[str],
    prefix_header: str,
    budget: int,
) -> list[str]:
    """Greedily pack complete lines into chunks that stay within `budget` tokens."""
    groups: list[str] = []
    cur: list[str] = []

    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        candidate = "\n".join(cur + [line_clean])
        if cur and count_tokens(f"{prefix_header}\n{candidate}") > budget:
            groups.append("\n".join(cur))
            cur = [line_clean]
        else:
            # Handle rare single line exceeding budget by sentence/word splitting.
            if count_tokens(f"{prefix_header}\n{line_clean}") > budget:
                words = line_clean.split()
                buf: list[str] = []
                for w in words:
                    if buf and count_tokens(f"{prefix_header}\n{' '.join(buf + [w])}") > budget:
                        groups.append(" ".join(buf))
                        buf = [w]
                    else:
                        buf.append(w)
                if buf:
                    cur = [" ".join(buf)]
            else:
                cur.append(line_clean)
    if cur:
        groups.append("\n".join(cur))
    return groups


def _make_chunk_id(doc_stem: str, sec_num: str, block_type: str, idx: int) -> str:
    safe_sec = re.sub(r"[^0-9A-Za-z.]+", "_", sec_num).strip("_") or "0"
    return f"{doc_stem}_s{safe_sec}_{block_type}_{idx:03d}"


def chunk_blocks(
    blocks: list[ParsedBlock],
    token_budget: int | None = None,
) -> list[Chunk]:
    """Convert ParsedBlocks into structure-aware Chunks strictly <= max_chunk_tokens."""
    budget = token_budget if token_budget is not None else settings.chunk_token_budget
    chunks: list[Chunk] = []
    counters: dict[tuple[str, str, str], int] = {}

    for blk in blocks:
        doc_meta = blk.doc_meta
        doc_stem = Path(doc_meta.file_name).stem
        prefix_header = f"{doc_meta.title} > Section {blk.section_number}: {blk.section_title}"

        # Merged page-split tables stay one logical chunk unless over the token budget.
        # Add a header note only when a continuation table was NOT merged (e.g. its
        # preceding section ended cleanly on the previous page without a table block).
        lines = blk.text.splitlines()
        if (
            blk.block_type == "table"
            and blk.table_continued_from_prev_page
            and blk.page_start == blk.page_end
            and lines
        ):
            header_note = f"[Table continued from previous page — columns: {', '.join(blk.table_headers)}]"
            piece_texts = _split_long_lines(lines, f"{prefix_header}\n{header_note}", budget)
            piece_texts = [f"{header_note}\n{p}" for p in piece_texts]
        elif blk.block_type == "table" and blk.table_headers:
            piece_texts = _split_long_lines(lines, prefix_header, budget)
        else:
            full_embed = make_embed_text(doc_meta.title, blk.section_number, blk.section_title, blk.text)
            if count_tokens(full_embed) <= budget:
                piece_texts = [blk.text]
            else:
                piece_texts = _split_long_lines(lines, prefix_header, budget)

        for piece in piece_texts:
            key = (doc_stem, blk.section_number, blk.block_type)
            counters[key] = counters.get(key, 0) + 1
            cid = _make_chunk_id(doc_stem, blk.section_number, blk.block_type, counters[key])
            embed_text = make_embed_text(doc_meta.title, blk.section_number, blk.section_title, piece)
            tok_count = count_tokens(embed_text)
            if tok_count > settings.max_chunk_tokens:
                raise ValueError(
                    f"Chunk {cid} exceeds max_chunk_tokens ({tok_count} > {settings.max_chunk_tokens})"
                )
            malformed = find_malformed_currency(piece)
            aliases = [blk.faq_id] if blk.faq_id else []
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    document=doc_meta.file_name,
                    document_title=doc_meta.title,
                    category=doc_meta.category,
                    document_code=doc_meta.document_code,
                    effective_date=doc_meta.effective_date,
                    section_number=blk.section_number,
                    section_title=blk.section_title,
                    block_type=blk.block_type,
                    page_start=blk.page_start,
                    page_end=blk.page_end,
                    clause_codes=blk.clause_codes,
                    text=piece,
                    embed_text=embed_text,
                    token_count=tok_count,
                    table_headers=blk.table_headers,
                    table_continued_from_prev_page=blk.table_continued_from_prev_page,
                    malformed_values=malformed,
                    aliases=aliases,
                    duplicate_count=1,
                    strategy="structured",
                )
            )
    return chunks


def build_baseline_chunks(
    pdf_path: Path,
    doc_meta: DocumentMeta,
    chunk_chars: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """Naive fixed-size character chunking baseline (700 chars, 100 overlap) for ablation."""
    size = chunk_chars if chunk_chars is not None else settings.baseline_chunk_chars
    ovlp = overlap if overlap is not None else settings.baseline_chunk_overlap
    step = max(1, size - ovlp)

    pages = extract_plain_pages(pdf_path)
    full_parts: list[str] = []
    page_offsets: list[tuple[int, int, int]] = []  # (start, end, page_num)
    cursor = 0
    for pno, txt in pages:
        seg = txt + "\n"
        page_offsets.append((cursor, cursor + len(seg), pno))
        full_parts.append(seg)
        cursor += len(seg)
    full_text = "".join(full_parts)

    def page_for_offset(pos: int) -> int:
        for s, e, pno in page_offsets:
            if s <= pos < e:
                return pno
        return pages[-1][0] if pages else 1

    doc_stem = pdf_path.stem
    chunks: list[Chunk] = []
    idx = 0
    for start in range(0, len(full_text), step):
        piece = full_text[start : start + size].strip()
        if not piece:
            continue
        idx += 1
        p_start = page_for_offset(start)
        p_end = page_for_offset(min(len(full_text) - 1, start + size - 1))
        cid = f"{doc_stem}_base_{idx:04d}"
        chunks.append(
            Chunk(
                chunk_id=cid,
                document=doc_meta.file_name,
                document_title=doc_meta.title,
                category=doc_meta.category,
                document_code=doc_meta.document_code,
                effective_date=doc_meta.effective_date,
                section_number="unknown",
                section_title="baseline_fixed_size",
                block_type="policy",
                page_start=p_start,
                page_end=p_end,
                text=piece,
                embed_text=piece,
                token_count=count_tokens(piece),
                malformed_values=find_malformed_currency(piece),
                strategy="baseline",
            )
        )
        if start + size >= len(full_text):
            break
    return chunks
