"""Phase 1 runner: parse PDFs, extract tables, chunk, deduplicate, and report stats.

Outputs:
  data/processed/chunks.jsonl          (structured + deduped, default)
  data/processed/chunks_nodedup.jsonl  (structured without dedup, for Phase 2 ablation B)
  data/processed/chunks_baseline.jsonl (naive 700 chars / 100 overlap, for Phase 2 ablation A)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.ingestion.chunker import build_baseline_chunks, chunk_blocks, load_tokenizer  # noqa: E402
from app.ingestion.dedup import deduplicate_chunks  # noqa: E402
from app.ingestion.pdf_parser import parse_pdf  # noqa: E402
from app.schemas import Chunk  # noqa: E402


def write_jsonl(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(ch.model_dump_json() + "\n")


def percentile(vals: list[int], q: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def main() -> None:
    pdfs = sorted(settings.data_dir.glob("sample_*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No sample_*.pdf found in {settings.data_dir}")

    _, tok_name = load_tokenizer()
    print(f"Tokenizer: {tok_name}")
    print(f"Strategy config: CHUNKING_STRATEGY={settings.chunking_strategy}, DEDUP_ENABLED={settings.dedup_enabled}\n")

    all_pre: list[Chunk] = []
    all_post: list[Chunk] = []
    all_baseline: list[Chunk] = []
    body_sections_by_doc: dict[str, set[str]] = {}

    print(f"{'Document':<14} {'Pre-Dedup':>10} {'Post-Dedup':>11} {'Removed':>8} {'Baseline':>9}  Types (post-dedup)")
    print("-" * 92)
    for pdf in pdfs:
        doc_meta, blocks = parse_pdf(pdf)
        body_sections_by_doc[doc_meta.file_name] = set(doc_meta.body_sections)
        pre_chunks = chunk_blocks(blocks)
        post_chunks = deduplicate_chunks(pre_chunks)
        base_chunks = build_baseline_chunks(pdf, doc_meta)

        all_pre.extend(pre_chunks)
        all_post.extend(post_chunks)
        all_baseline.extend(base_chunks)

        type_counts = dict(sorted(Counter(c.block_type for c in post_chunks).items()))
        print(
            f"{pdf.name:<14} {len(pre_chunks):>10} {len(post_chunks):>11} "
            f"{len(pre_chunks) - len(post_chunks):>8} {len(base_chunks):>9}  {type_counts}"
        )

    print("-" * 92)
    tot_types = dict(sorted(Counter(c.block_type for c in all_post).items()))
    print(
        f"{'TOTAL':<14} {len(all_pre):>10} {len(all_post):>11} "
        f"{len(all_pre) - len(all_post):>8} {len(all_baseline):>9}  {tot_types}\n"
    )

    # Save outputs
    write_jsonl(settings.processed_dir / "chunks.jsonl", all_post)
    write_jsonl(settings.processed_dir / "chunks_nodedup.jsonl", all_pre)
    write_jsonl(settings.processed_dir / "chunks_baseline.jsonl", all_baseline)

    # Token distribution
    toks = [c.token_count for c in all_post]
    over_512 = sum(1 for t in toks if t > 512)
    print("TOKEN LENGTH DISTRIBUTION (post-dedup structured chunks, including embed prefix):")
    print(
        f"  count={len(toks)} | min={min(toks)} | p25={percentile(toks, 0.25)} | "
        f"p50={percentile(toks, 0.50)} | p75={percentile(toks, 0.75)} | "
        f"p95={percentile(toks, 0.95)} | max={max(toks)} | >512={over_512}"
    )

    # Check histogram buckets
    buckets = [(0, 100), (101, 200), (201, 300), (301, 400), (401, 460), (461, 512), (513, 9999)]
    print("  Histogram:", {f"{lo}-{hi}": sum(1 for t in toks if lo <= t <= hi) for lo, hi in buckets})

    # Verify zero chunks use missing body sections, zero '**' or '`', malformed count
    bad_sec = [
        (c.chunk_id, c.document, c.section_number)
        for c in all_post
        if c.section_number not in body_sections_by_doc.get(c.document, set())
    ]
    md_leaks = [c.chunk_id for c in all_post if "**" in c.text or "`" in c.text]
    malformed_chunks = [(c.chunk_id, c.document, c.section_number, c.malformed_values, c.duplicate_count) for c in all_post if c.malformed_values]
    continued_chunks = [(c.chunk_id, c.document, c.section_number, c.page_start) for c in all_post if c.table_continued_from_prev_page]
    rupee_count = sum(c.text.count("₹") for c in all_post)
    print(f"\nQUALITY CHECKS:")
    print(f"  Chunks with missing/TOC-only section: {len(bad_sec)} {bad_sec[:5]}")
    print(f"  Chunks with leaked '**' or '`':       {len(md_leaks)}")
    print(f"  Total '₹' symbols in post-dedup text: {rupee_count}")
    print(f"  Malformed values flagged:             {len(malformed_chunks)} -> {malformed_chunks}")
    print(f"  Page-split continued table chunks:    {len(continued_chunks)} -> {continued_chunks}")

    # Body sections found per doc
    print("\nBODY SECTIONS DETECTED (never from TOC):")
    for doc, secs in sorted(body_sections_by_doc.items()):
        top = sorted({s.split('.')[0] for s in secs}, key=lambda x: int(x) if x.isdigit() else 999)
        print(f"  {doc}: top-level={top}")

    # Print requested full chunk texts
    def show_chunk(label: str, predicate) -> None:
        matches = [c for c in all_post if predicate(c)]
        print("\n" + "=" * 80)
        print(f"CHUNK INSPECT: {label} ({len(matches)} match(es))")
        print("=" * 80)
        for c in matches[:1]:
            print(json.dumps({
                "chunk_id": c.chunk_id,
                "document": c.document,
                "section": f"Section {c.section_number}: {c.section_title}",
                "block_type": c.block_type,
                "pages": f"{c.page_start}-{c.page_end}",
                "token_count": c.token_count,
                "duplicate_count": c.duplicate_count,
                "aliases_sample": c.aliases[:8],
                "aliases_total": len(c.aliases),
                "malformed_values": c.malformed_values,
                "table_continued_from_prev_page": c.table_continued_from_prev_page,
            }, indent=2, ensure_ascii=False))
            print("--- FULL TEXT ---")
            print(c.text)

    show_chunk("Loan Foreclosure (sample_5.pdf Section 6.2)", lambda c: c.document == "sample_5.pdf" and c.section_number == "6.2")
    show_chunk("FD Rate Table (sample_1.pdf Section 1 table)", lambda c: c.document == "sample_1.pdf" and c.section_number == "1" and c.block_type == "table")
    show_chunk("Savings Slab (sample_4.pdf Section 2 table)", lambda c: c.document == "sample_4.pdf" and c.section_number == "2" and c.block_type == "table")
    show_chunk("2FA Rule (sample_6.pdf ops)", lambda c: c.document == "sample_6.pdf" and c.block_type == "ops" and "2FA" in c.text)
    show_chunk("Page-Split Table (sample_4.pdf Section 21 p.9 continuation)", lambda c: c.document == "sample_4.pdf" and c.section_number == "21" and c.table_continued_from_prev_page)


if __name__ == "__main__":
    main()
