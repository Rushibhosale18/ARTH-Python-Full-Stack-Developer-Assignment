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

### Baseline (`88ad6db`, `test_v1` seen — superseded by Two-Pool below)
- Single-pool ablation initially looked like `no_faq` beat `with_faq` on section MRR, but auditing all 60 FAQs ([find_faq_only_facts.py](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/scripts/find_faq_only_facts.py)) proved dropping FAQs lost real FAQ-only facts (`DICGC ₹5,00,000` limit, `UPI cannot be cancelled`, `no P2P/P2M UPI fee`, `Cards -> Controls` per-card freeze/unfreeze, `U69` explanation, and 2 FAQ conflict phrasings).
- Baseline also used a loose token heuristic for naive `A` chunks and had only 3 unanswerable queries. `test_v1` (25 Qs) is disclosed as **already seen**; a fresh **`test_v2` (18 Qs)** holdout was frozen at `eb0bf50` before any two-pool tuning and reserved to run **once** at the end of Phase 3.

### Final Phase 2 Decision (strictly from `dev`, `35` Qs)
- **Decision:** **Two-pool hybrid retrieval `TP_D_two_pool_rrf_8_2`** (`k_policy = 8` from `dedup_no_faq`, `k_faq = 2` from `dedup_faq_only`, `BAAI/bge-small-en-v1.5` + `BM25Okapi` via `RRF k = 60`, **`RERANK_ENABLED = false`**, **gate threshold `0.52`**), ChromaDB `anonymized_telemetry=False`.
- **Alternatives:** Baseline 700/100 (`A`), no-dedup structured (`B`), single-pool `C`/`D`, two-pool `dense` (`TP_C`), pool sizes `5+2`, `6+1`, `6+2`, reranker (`E`).
- **Why (dev numbers only):**
  - **Unified evidence metric (`ev_all`):** `A_k5 = 0.704`, `A_k8 = 0.741`, `B = 0.667`, `C = 0.815`, `D_single = 0.852`, `TP_D 6+2 = 0.889`, **`TP_D 8+2 = 0.963` (`26/27`!)**.
  - **Strict section metric (`s_all` / `multi_all` / `s_MRR`):** `B = 0.222 / 0.000 / 0.333`, `C = 0.593 / 0.273 / 0.583`, `D_single = 0.778 / 0.636 / 0.594`, **`TP_D 8+2 = 0.926 / 0.909 / 0.805`**, at `p50 = 22.3 ms`, `p95 = 23.9 ms`.
  - **Two pools preserve FAQ-only facts** while guaranteeing policy/table/ops always occupy the first 8 slots and outrank FAQs on conflicts (`k_faq = 2` beat `k_faq = 1` on `ev_hit`: `0.963` vs `0.926`).
  - **Reranker stays OFF:** `TP_D 8+2` already gets `26/27` evidence hits and `25/27` section hits at `22.3 ms` p50; in the baseline measurement, loading `Xenova/ms-marco-MiniLM-L-6-v2` added `+96.3 MB` RSS (`458.0 → 554.3 MB`) and ~`64×` slower latency.
  - **Low gate threshold (`0.52`):** Blocks `3/4` clearly off-topic dev queries (`weather`, `quicksort`, `butter chicken`) with **`0/27` false abstentions**. In-domain unsupported queries (`education loan`, `car loan`, `NRI`, `overdraft`) flow to the grounded LLM for `not_found`.
- **Measured effect:** Full tables and remaining dev failure log in [EVALUATION.md](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/docs/EVALUATION.md).
- **Fair `k=10` baseline addition (Phase 3 start):** Added `A_baseline_dense_k10` (`ev_all = 0.741`, `ev_hit = 0.963`, `ev_rec = 0.858`, `ev_MRR = 0.864`, `p50 = 10.6 ms`). At identical `k = 10`, `TP_D_two_pool_rrf_8_2` leads on `ev_all` by **`+0.222` (`0.741 → 0.963`)**.

---

## Phase 3 — Grounded Generation

- **Decision:** Use **`gemini-2.5-flash` (`thinking_budget = 0`, `temperature = 0.0`, JSON mode)** via the `google-genai` SDK behind a small `LLMClient` protocol with SHA-256 disk caching and `4.5s` rate throttling.
- **Alternatives:** `gemini-3.8-flash` (available on key, **rejected for latency**: took `58.7s–109.0s` per query on dev with default thinking enabled vs **`1.3s–1.9s`** raw / `4.6s–4.9s` throttled on `gemini-2.5-flash` with `thinking_budget = 0`); `gemini-2.5-flash-lite` (failed JSON mode on `v1`).
- **Why key design choices:**
  - **FAQ section-ref stripping:** Strips `"Under Section X"`, `"As per Section X"`, and `"[Reference ...]"` from FAQ text *sent to the LLM only* so wrong FAQ citations (`4.1`/`4.2`) never leak into answers; citations are built server-side from chunk metadata only.
  - **Query rewriter (before retrieval & gate):** Translates Hinglish/Marathi/non-ASCII and resolves multi-turn follow-ups before retrieval and gating; rejects any rewrite that introduces unseen numbers. Removed English pronoun `"me"` after dev caught an unnecessary rewrite on `Q61`.
  - **Deterministic number verifier:** Normalizes `₹`, commas, lakh/`L`, `%`, `T+N`; preserves malformed tokens (`₹1,00,0`, `₹5,00,0`) as distinct keys so silent repairs fail verification; allows numbers supplied in the user's question; **blocks unsupported arithmetic** (tested on `₹5,00,000` savings slab and `₹2,00,000` processing fee).
  - **Bounded TTL memory + single retry + safe fallback:** Retries once on JSON/citation/number failure (`retry_count = 1` on `dev` and `test_v2`, self-correcting `Q25` and `Q74`); falls back to retrieved passages + notice on error/429 without crashing.
- **Measured effect:**
  - **`dev` (35 Qs, after root-cause fixes):** `answer_correctness = 0.815`, `status_accuracy = 0.886`, `groundedness = 0.943`, `citation_all_accuracy = 0.943`, `abstention_accuracy = 1.000`, `false_abstention_rate = 0.111` (2 transient API fallbacks + 1 known retrieval miss `Q34`), `p50 = 4,589 ms`, `avg_tokens = 2,727`.
  - **`test_v2` (18 unseen Qs, run ONCE unchanged):** `answer_correctness = 0.833`, `status_accuracy = 0.889`, `groundedness = 0.944`, `citation_hit_accuracy = 0.944`, `citation_all_accuracy = 0.889`, **`abstention_accuracy = 1.000` (`6/6`), `false_abstention_rate = 0.000` (`0/12`)**, `p50 = 4,915 ms`, `p95 = 7,183 ms`, `avg_tokens = 2,816`.

### Phase 3 Post-Holdout Hardening (applied on `dev` only; `test_v2` NOT re-run)
- Switched `LLM_MODEL` explicitly to **`gemini-3.5-flash-lite`** (`gemini-2.5-flash` was deprecated Dec 1, 2026 and auto-rerouted to `3.5-flash-lite`).
- Added short exponential backoff (`max_transient_retries = 2`, base `1.5s`) on `503`/`429`/transient errors before falling back.
- Added general **product/tier isolation** and **exact table-row matching** rules to `SYSTEM_PROMPT` (preventing Luxe-vs-Metal mix-ups like `Q78` and adjacent-row SLA confusion like `Q07`).
- Re-ran **`dev` only**: `answer_correctness` `22/27 → 24/27 (0.889)`, `status_accuracy` `31/35 → 33/35 (0.943)`, `groundedness` `33/35 → 35/35 (1.000)`, `citation_all` `33/35 → 34/35 (0.971)`, `fallbacks` `2 → 0`, `retries` `1 → 0`. **`test_v2` (`10/12`) remains untouched and labeled as measured before these fixes.**




