# Architecture & Engineering Decisions

Each entry records what was chosen, alternatives considered, why, and the measured effect from scripts in this repo.

---

## Phase 0 — Data Audit & Repository Setup

- **Decision:** Keep a clean Python 3.11 virtual environment (`backend/.venv` via `uv`) and audit all 6 PDFs with both PyMuPDF and `pdfplumber` before writing any app code.
- **Alternatives:** Jump straight into LangChain `PyPDFLoader` + fixed-size chunking; rely solely on the notes in `AGENTS.md`.
- **Why:** Relying on unverified assumptions would have introduced silent parsing bugs — specifically, `AGENTS.md` originally assumed `U+25A0` for rupee signs, whereas raw PDF stream inspection showed ReportLab emits `/F3 (ZapfDingbats) (n)` (extracted as `I` in PyMuPDF and `n` in `pdfplumber`). We also caught missing TOC sections in 5 of 6 PDFs, leaked markdown markers, and `EXT` operational annexures glued after `Q100`.
- **Measured effect:** 152 pages audited; 686 ZapfDingbats rupee glyphs identified (0 `U+25A0` chars); 600 FAQ items confirmed to contain 60 distinct Q&As (69.6% of total text); 9 mid-table page splits mapped; 5 PDFs confirmed to have missing body sections listed in the page-1 TOC.

---

## Phase 1 — Parsing, Table Extraction, Chunking & Deduplication

### 1. Font-aware rupee restoration (body text and tables)
- **Decision:** Convert `ZapfDingbats` spans to `₹` strictly by checking `span["font"]` inside PyMuPDF `get_text("dict")`, reusing the exact same `spans_to_text()` function for both body lines and clipped table cells.
- **Alternatives:** Regex replacement on `U+25A0` (fails: 0 hits); regex replacement on `I(?=\d)` / `n(?=\d)` (fragile against real identifiers/codes like `I1` or `n2`); OCR (slow, unnecessary for vector PDFs).
- **Why:** Auditing all spans across all 152 pages proved `Counter({('ZapfDingbats', 'I'): 686})` — 100% of ZapfDingbats glyphs are the missing rupee sign. Checking the font guarantees exact restoration (including shorthand forms `₹1L`, `₹1.2L`, `₹5L`, `₹10L`, `₹1.5L/mo`) with zero false positives on real letters.
- **Measured effect:** `170` `₹` symbols in the post-dedup structured chunks (`686` pre-dedup across all pages), `0` false positives in unit tests (`test_spans_to_text_leaves_real_letters_unchanged`).

### 2. Body-only section metadata & TOC/markdown stripping
- **Decision:** Strip page-1 TOC markdown link lines (`• [Section X: ...](#section-x)`), strip leaked `**` and backticks, and derive `section_number` / `section_title` solely from actual body headings (including `Section <DOC>-EXT-NNN` annexures glued after `Q100`).
- **Alternatives:** Parse TOC titles for metadata; keep `EXT` annexures merged into `Q100`; keep raw markdown markers.
- **Why:** 5 of 6 PDFs list non-existent sections in their TOC (`sample_1`: Sec 21; `sample_2/3/4`: Sec 22; `sample_6`: Sec 21 & 22). Leaving `FDW-EXT-001` / `KYC-EXT-001..003` glued onto `Q100` broke FAQ deduplication (63 FAQs instead of 60) and hid compliance facts under an FAQ section.
- **Measured effect:** `0` chunks reference a missing/TOC-only section; `0` chunks contain `**` or backticks; all 6 PDFs yield exactly `10` distinct FAQ chunks each (`60` total).

### 3. Cross-page table header carry-forward & row-sentence formatting
- **Decision:** Detect split tables (first table near top of page `p+1`, no intervening heading, matching column count, data-row shape) and carry the previous page's headers forward with an explicit `[Table continued from previous page — columns: ...]` line. Format every row as `Col1: Val1 | Col2: Val2 | ...` and never split mid-row.
- **Alternatives:** Raw flattened table text (drops column alignment on page 9 of `sample_4.pdf` Sec 21 and splits tenure from rates in FD tables).
- **Why:** Embeddings and BM25 lose accuracy when a row says `₹0 (Free)` without `Banking Service: UPI & IMPS Outward Transfers`. Preserving header+value pairs per row keeps every table chunk self-contained.
- **Measured effect:** `8` continued table chunks tagged with `table_continued_from_prev_page=True` and full headers carried forward (verified on `sample_4.pdf` Sec 21 p.8→p.9); FD rate table keeps all 5 tenure rows with both regular and senior rates in 1 chunk (`299` tokens).

### 4. Structure-aware chunking vs naive fixed-size baseline
- **Decision:** Chunk by policy section/subsection, single FAQ pair, `ops` section, or row-packed table, prefixed with `"document_title > Section X: title"` for embedding (`embed_text`). Enforce `<= 512` tokens (target budget `460` using a BERT uncased WordPiece tokenizer with padding/truncation disabled). Keep a naive `700`-char / `100`-overlap baseline selectable by config (`data/processed/chunks_baseline.jsonl`).
- **Alternatives:** Only fixed-size 700-char chunking (slices across tables, policies, and FAQ pairs).
- **Why:** `BAAI/bge-small-en-v1.5` silently truncates inputs beyond 512 tokens. Prefixing `"document > section"` injects provenance into embeddings without polluting displayed text. Keeping the naive baseline lets Phase 2 measure the exact retrieval gain of structure-aware chunking.
- **Measured effect:** `139` post-dedup structured chunks (`min=38, p25=127, p50=161, p75=171, p95=223, max=458`, `0` chunks > 512 tokens) vs `845` naive baseline chunks. *Note:* local token counting used the cached `all-MiniLM-L6-v2` `tokenizer.json` (identical `bert-base-uncased` 30,522-token WordPiece vocabulary); Phase 2 will re-verify against `BAAI/bge-small-en-v1.5`'s exact tokenizer once `fastembed` is installed.

### 5. Deduplication with alias preservation
- **Decision:** Normalize FAQ IDs/codes/rotating numbers and `Standards N` section numbers/codes strictly for signature matching, collapse duplicates into 1 canonical chunk, and preserve every merged section number and code in `aliases` + `duplicate_count`. Preserve malformed values (`₹1,00,0`, `₹5,00,0`) verbatim in text and flag them in `malformed_values`.
- **Alternatives:** Delete repeated `Standards N` sections (loses unique facts like card contactless limit, EMI rate, 2FA threshold); leave duplicates in place (top-k fills with 10 copies of one FAQ).
- **Why:** Collapsing while keeping aliases shrinks the index dramatically without losing any fact, section reference, or clause code. Flagging malformed values prevents silent fabrication.
- **Measured effect:** `849` → `139` structured chunks (**710 duplicates removed, 83.6% reduction**); FAQs `600` → `60` (`dup=10` each); `Standards N` / `ops` collapsed to 1 chunk per doc (plus 1 `FDW-EXT` and 1 deduped `KYC-EXT` with `dup=3`); 4 table chunks retain malformed values flagged verbatim (`₹5,00,0` in `sample_4`, `₹1,00,0` in `sample_5`).

### 6. Nuance rules captured for Phase 2–3
- `sample_4.pdf` `"₹21 + 18% GST"` (Sec 3) vs `"₹21 + GST"` (Sec 21) are treated as consistent, not conflicting.
- UPI daily limits keep both wordings with separate citations: `"per calendar day"` for the amount (`sample_2` Sec 1) and `"rolling 24-hour"` for the 20-transaction count (`sample_4` Sec 3).

### Phase 1 Fixes (before Phase 2)
- Replaced broad regex code detection with an explicit list of FinBase generated code patterns (`REAL_CODE_RE`), excluding real product/security standards (`AES-256`, `SHA-256`, `PCI-DSS`, `MMTC-PAMP`, `PL-MICRO`, `PL-CORE`, `PL-PRIME`, `PL-EXECUTIVE`). Added `test_dedup_preserves_all_distinct_fact_values_per_document`: **0 fact values lost** across all 6 PDFs.
- Merged true mid-table page splits into one logical table block keeping `page_start`–`page_end` (e.g., `sample_4` Sec 21 now 1 chunk spanning pp. 8–9). Total chunks: `842` pre-dedup → **`125` post-dedup** (`717` removed, `85.2%` reduction).
- Added session-scoped `conftest.py` fixtures (pytest dropped `357s` → `102.75s`, 19/19 passed), verified token lengths against the real **`BAAI/bge-small-en-v1.5`** tokenizer (`min=38, p50=162, max=458, >512=0`), and passed `ruff check`.

---

## Phase 2 — Retrieval & Evaluation

- **Decision:** Use **Config D (`dedup_no_faq`, `BAAI/bge-small-en-v1.5` dense + `BM25Okapi` via `RRF k=60`, `k=8`, `RERANK_ENABLED=false`)** as the primary retriever, with ChromaDB `anonymized_telemetry=False`.
- **Alternatives:** Baseline 700/100 dense (`A`), no-dedup structured (`B`), dedup with FAQ (`C`/`D` with FAQ), diversity filter (`D+div`), ONNX cross-encoder reranker (`E`: `Xenova/ms-marco-MiniLM-L-6-v2`).
- **Why:**
  - **Dedup (`B → C`):** Without dedup, `hit@5` collapsed to `0.280` (dev) / `0.292` (test) because repeated FAQ and `Standards N` copies filled top-5. Dedup raised `hit@5` to `0.840` / `0.875`.
  - **Excluding FAQ from primary index:** Removing FAQs jumped `MRR` from `0.561 → 0.850` (dev) and `0.616 → 0.896` (test) and doubled test multi-chunk `all@5` (`0.375 → 0.750`), because FAQs echoed conversational wording (and some cited wrong sections like `4.1`/`4.2`!). *Trade-off:* two FAQ-only conflict statements (`Luxe calendar year`, `loan tenure omitting 18`) require noting or secondary FAQ lookup in Phase 3.
  - **Disabling reranker (`E`):** Added **`+96.3 MB` RSS** (`458.0 → 554.3 MB` total alongside 5 indices) and **`64×` slower p50 latency** (`12.6 → 807.9 ms` test) for **`+0.000` MRR** on test (`+1` multi-chunk hit). Too expensive for Render's 512 MB free tier.
  - **Diversity filter (`D+div`):** `0.000` metric delta post-dedup; redundant once dedup collapses copies.
  - **Relevance gate:** A pure top-1 dense cosine gate peaked at `0.71` on dev, wrongly blocking **44–46%** of answerable queries (especially Hinglish/Marathi/typos, `sim=0.485–0.605`) while still letting in-domain unanswerable `Q26` (`"30-year home loan"`, `sim=0.7165`) pass. In Phase 3, keep the gate conservative and rely on the grounded LLM's `not_found` classification.
- **Measured effect:** See full tables and question-by-question failure log in [EVALUATION.md](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/docs/EVALUATION.md).

