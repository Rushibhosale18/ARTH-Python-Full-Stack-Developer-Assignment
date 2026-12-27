# FinBase Knowledge Base — Phase 0 Data Audit

**Audit date:** 2026-12-27  
**Scripts used:**
- [audit_data.py](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/scripts/audit_data.py) → [data_audit_raw.json](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/docs/data_audit_raw.json)
- [audit_deep.py](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/scripts/audit_deep.py)
- [audit_verify_details.py](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/scripts/audit_verify_details.py)
- [audit_tables_and_glyphs.py](file:///C:/Users/Rushi/.gemini/antigravity/scratch/finbase-rag/scripts/audit_tables_and_glyphs.py)

**Source of truth:** `backend/data/sample_1.pdf` … `sample_6.pdf` (all generated with ReportLab, PDF 1.4, Effective Date: `October 1, 2026`).

---

## 1. Corpus Overview

| File | Pages | Document Title | Document Code | Total Chars | FAQ Chars (%) | TOC Lines | Tables (PyMuPDF / pdfplumber) |
|---|---:|---|---|---:|---:|---:|---:|
| `sample_1.pdf` | 25 | FinBase Fixed Deposits & Wealth Products Master Guidelines | `FB-POL-FDW-2026-V3` | 81,745 | 58,483 (71.5%) | 23 | 17 / 17 |
| `sample_2.pdf` | 25 | FinBase Payments, UPI & Refund Settlement SOP | `FB-SOP-PAY-2026-V4` | 80,684 | 53,978 (66.9%) | 23 | 20 / 20 |
| `sample_3.pdf` | 26 | FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement | `FB-POL-CC-2026-V5` | 93,987 | 65,319 (69.5%) | 23 | 20 / 20 |
| `sample_4.pdf` | 25 | FinBase Digital Savings Accounts & Banking Operations Manual | `FB-POL-SAV-2026-V3` | 81,272 | 56,728 (69.8%) | 23 | 22 / 22 |
| `sample_5.pdf` | 26 | FinBase Personal Loans Master Policy & Operational Manual | `FB-POL-PL-2026-V4` | 85,459 | 58,289 (68.2%) | 23 | 16 / 16 |
| `sample_6.pdf` | 25 | FinBase KYC Verification, Compliance & Security Master Document | `FB-POL-KYC-SEC-2026-V5` | 82,737 | 59,431 (71.8%) | 23 | 15 / 15 |
| **Total** | **152** | **6 documents** | — | **505,884** | **352,228 (69.6%)** | **138** | **110 / 110** |

*Note on `CropBox` warning:* All PDFs omit `/CropBox` (defaulting to `/MediaBox`), harmless but produces stderr noise in `pdfplumber` unless suppressed.

---

## 2. Verification of Every Claim in `AGENTS.md` ("What is actually in the data")

| # | Claim in `AGENTS.md` | Verdict | Evidence & Exact Counts |
|---|---|---|---|
| **1** | Each PDF has 25–26 pages, a TOC with anchor links (strip it), numbered sections, tables, and a FAQ section. | **Confirmed (with nuance)** | Pages: 25, 25, 26, 25, 26, 25. Every PDF has **23 TOC lines on page 1** (`• [Section X: ...](#section-x)`). **Nuance:** these are literal Markdown strings rendered as plain text — **not** real PDF link annotations (`page.get_links()` returns `0`, `doc.get_toc()` returns `0`). Also see Section 3 below: **5 of 6 PDFs have TOC entries that do not exist as body headings.** |
| **2** | Each FAQ has 100 items but only 10 distinct Q&As, repeated ~10 times with different codes & boilerplate bullets. FAQs are ~2/3 of the text. | **Confirmed** | **Every** PDF has exactly `100` FAQ blocks (`Q001`–`Q100`) starting on page 8 (`sample_1`, `sample_6`) or page 9 (`sample_2`–`sample_5`). Normalizing the ID and trailing `(… case N)` yields **exact `Counter({10: 10})`** in all 6 PDFs (10 distinct Q&As × 10 copies each = 60 distinct FAQs total across 600 items). Codes like `WLTH-POL-001`/`011`, `WLT-CAT-02`/`04`, `WLTH-SEBI-0001`/`0011` rotate. FAQ text is **66.9%–71.8%** of total characters (**69.6%** overall — slightly over two thirds). |
| **3** | Many `"Standards N"` sections are templated copies differing only in numbering/codes, yet hold real facts found nowhere else. Do not delete; collapse and keep aliases. | **Confirmed (refined wording)** | Every PDF has **14–17 repeated templated sections** before Section 21 (87 duplicate sections total across the corpus):<br>• `sample_1`: Sections **6–20** (15×) — *Liquid fund instant redemption limit up to ₹50,000/day* (`Guideline x.4`).<br>• `sample_2`: Sections **4–20** (17×) — *HTTP 504 / U69 auto-retry, BharatQR, UPI 123Pay, NIPL cross-border* (`Protocol x.1–x.7`).<br>• `sample_3`: Sections **4–20** (17×) — *Contactless tap-to-pay without PIN capped at ₹5,000/txn* (`Rule x.1`); *EMI conversion from 14% p.a. above ₹2,500* (`Rule x.7`).<br>• `sample_4`: Sections **4–20** (17×) — *Auto-sweep, nomination, FEMA, DBT/Aadhaar seeding, doorstep banking* (`Rule x.1–x.7`).<br>• `sample_5`: Sections **7–20** (14×) — *High-value exposure review exceeding ₹10,00,000* (`Clause x.6`).<br>• `sample_6`: Sections **7–20** (14×) — *2FA enforcement above ₹2,000* (`Standard x.2`), *HSM/biometric, device binding, root detection, CERT-In reporting*.<br>**Minor nuance:** literal phrase `"security cap"` has `0` hits in `sample_6.pdf`, though real unique numeric limits exist across the repeated sections (`₹50,000`, `₹5,000`, `14%` / `₹2,500`, `₹10,00,000`, `₹2,000`). |
| **4** | The rupee sign shows as a black box (`U+25A0`) in the PDFs. Replace it with `₹` only when it directly precedes a digit. | **Partially disproved — critical parser bug if followed literally!** | **0 occurrences** of `U+25A0` exist in either PyMuPDF or `pdfplumber` text output across all 6 PDFs!<br>**Actual root cause** (verified from raw PDF content stream of `sample_1.pdf` p.1):<br>`/F3 8.5 Tf (n) Tj /F1 8.5 Tf (1,000 ...)` where `/F3` is **`ZapfDingbats`** (visual glyph: solid black square) and `/F1` is `Helvetica` (`WinAnsiEncoding`).<br>• **PyMuPDF** extracts that `ZapfDingbats` span as ASCII **`I`** (e.g., `I1,000`, `I1,00,000`, `I1L`, `I5,00,0`, `I1,00,0`) — **686 occurrences** across the 6 PDFs (`121, 49, 145, 235, 88, 48` per PDF).<br>• **`pdfplumber`** extracts it as **`n`** (`n1,000`, `n50,00,000`) and emits `(cid:127)` for bullet points (`•`).<br>• **Consequence:** replacing `\u25a0(?=\d)` would match **0 times**! In Phase 1, replace using **font-aware span inspection** in PyMuPDF (`span["font"] == "ZapfDingbats"` and `span["text"]` right before a digit/amount → `₹`), with zero false positives against real ASCII `I`. Also note shorthand forms like `I1L`, `I10L`, `I1.2L`, `I5L`, `I1.5L/mo`. |
| **5** | Tables continue across pages. Carry the header row forward and keep each row with its column names. | **Confirmed** | **9 true mid-table splits** (where the next page's table begins directly with a data row without repeating the header):<br>• `sample_1.pdf` p.5→6 (`Asset Class`, p.6 starts with `['Fixed Deposit (1-2 Yr)', ...]`).<br>• `sample_2.pdf` p.2→3 (`PAY-ERR-504`) & p.5→6 (`PAY-ERR-1302`).<br>• `sample_3.pdf` p.3→4 (`CC-SEC-603`) & p.5→6 (`CC-SEC-1104`).<br>• `sample_4.pdf` p.2→3 (`SAV-OPS-501`), p.7→8 (`SAV-OPS-1804`), and **p.8→9 (Section 21 Master Schedule of Savings Account Charges** — 4 trailing rows on p.9: UPI/IMPS, NEFT/RTGS, and both Account Closure Fee rows!).<br>• `sample_6.pdf` p.3→4 (`Mobile App VAPT`).<br>PyMuPDF and `pdfplumber` agree on total table count (**110** each). |
| **6** | Two malformed values: loan cancellation fee `"₹1,00,0"` (loans schedule) and contactless tap daily limit `"₹5,00,0"` (savings tables). Never silently repair. | **Confirmed (with exact counts)** | • `sample_5.pdf` p.9 (Section 21 table): `Loan Cancellation / Reversal Fee` → **`I1,00,0 + Interest accrued during cooling days`** (**1 occurrence**).<br>• `sample_4.pdf` pp.2–8 (`SAV-OPS-x03` rows, Sections 4–20 tables): `Contactless Tap` Daily Limit → **`I5,00,0`** (**17 occurrences**, one per repeated ops table; monthly limit `I25,000` makes `I5,00,0` even more clearly suspicious — never silently fix!).<br>No other malformed currency numbers, dates, percentages, or `TODO`/`NaN` placeholders were found across the 6 PDFs (other regex hits like `I1,00` were prefixes of valid `I1,00,000` Indian-grouped numbers). |
| **7a** | Conflict: UPI reversal (`sample_2` Sec 2 vs Sec 21). | **Confirmed** | • `sample_2.pdf` p.2 (Sec 2): failed transactions reversed within **`T+2 business days`**, compensation `₹100 per calendar day` beyond `T+2` generally.<br>• `sample_2.pdf` p.8 (Sec 21 matrix): **P2P UPI** Regulatory SLA **`T + 1 Day`**, FinBase SLA `T + 2 Business Days`, compensation beyond `T+2`. For **P2M, ATM, POS**, Regulatory SLA is **`T + 5 Days`** and compensation starts **beyond `T+5`**. IMPS: `T+1`. Recurring mandate: Reg `T+2`, FinBase `T+1`. |
| **7b** | Conflict: Card Luxe fee waiver (`sample_3` Sec 1.2 vs FAQ). | **Confirmed** | • `sample_3.pdf` p.2 (Sec 1.2): spend exceeds `₹1,20,000` in the **`preceding membership year`**.<br>• `sample_3.pdf` FAQ `Q002` (×10 copies): spend exceeds `₹1,20,000` in the **`previous calendar year`**. |
| **7c** | Conflict: Loan tenures (`sample_5` Sec 3 vs FAQ). | **Confirmed** | • `sample_5.pdf` p.2 (Sec 3 table): `PL-MICRO` includes **`12, 18, 24`** months (`12, 18, 24, 36, 48, 60` overall).<br>• `sample_5.pdf` FAQ `Q009` (×10 copies): `"tenure options of 12, 24, 36, 48, and 60 months"` — **omits `18`**. |
| **7d** | Conflict: Loan mandate / stamp duty (`sample_5` Sec 4.2 vs Sec 21). | **Confirmed** | • `sample_5.pdf` p.2 (Sec 4.2): **`₹150 to ₹400`** depending on state of execution.<br>• `sample_5.pdf` p.9 (Sec 21): **`₹150 - ₹350 (State Stamp Duty)`**. |
| **8** | Loan FAQs cite wrong section numbers: foreclosure is in Sec 6.2 (FAQ says 4.2), part-prepayment is in Sec 6.1 (FAQ says 4.1). Assignment example also says 4.2. | **Confirmed** | • `sample_5.pdf` actual body headings (p.3): **`Section 6.1: Part-Prepayment Terms`** and **`Section 6.2: Foreclosure Charges & Rules`**. (Sec 4.1 is APR, Sec 4.2 is Processing Fees.)<br>• FAQ `Q001`, `Q002`, `Q003` (30 items total) all cite **`Section 4.2`** for foreclosure; `Q004` (10 items) cites **`Section 4.1`** for part-prepayment. `Q010` (10 items) cites `Section 4.2` for processing fee, which IS right.<br>• `docs/AIML_Engineering_Assignment.docx` Section 3 example literally says: `Source: Personal Loan Policy — Section 4.2`. |
| **9** | 18% GST on foreclosure appears in Sec 21 and FAQ, not in Sec 6.2. Complete answer needs both chunks. | **Confirmed** | • `sample_5.pdf` Sec 6.2 (p.3) states `3%` (<24 months) and `1.5%` (≥24 months) with **NO mention of GST**.<br>• Sec 21 (p.9) lists `18% GST Extra` in the `Tax Applicability` column for both foreclosure rows.<br>• FAQs `Q001`/`Q002` also state `plus 18% GST`. |
| **10** | Fixed deposits Sec 22 explicitly lists services NOT offered (crypto, agri land loans, intraday tips, chit funds). | **Confirmed** | `sample_1.pdf` p.8 (`Section 22: Explicit Product Exclusions & Unsupported Services Policy`) lists: Cryptocurrency/Bitcoin/Ethereum, Agricultural Property/farmland loans, Speculative Intraday/F&O tips, Unregulated Chit Funds/Ponzi Schemes. Also covered in 3 of the 10 distinct FAQs in `sample_1.pdf`. Note: **none** of the other 5 PDFs have a dedicated exclusions section. |
| **11** | Savings interest is incremental by slab, not one rate on the whole balance. | **Confirmed** | `sample_4.pdf` p.2 (Sec 2 table): Up to `₹1,00,000` → `3.50% p.a.`; Above `₹1,00,000` to `₹10,00,000` → `6.00% p.a.` (*"Incremental balance above ₹1L"*); Above `₹10,00,000` → `7.00% p.a.` (*"Incremental balance above ₹10L"*). Quarterly compounding. |

---

## 3. Additional Issues Missed by `AGENTS.md`

1. **Broken/missing TOC section headings in 5 of 6 PDFs.**  
   Every PDF TOC lists Sections `1`–`23`, but the body skips sections in 5 PDFs:
   - `sample_1.pdf`: missing `Section 21` (*Master Fixed Deposit Interest Rate Matrix* — table actually lives in Section 1).
   - `sample_2.pdf`: missing `Section 22` (*Dispute Arbitration and Chargeback Workflow*).
   - `sample_3.pdf`: missing `Section 22` (*Reward Points Accrual and Redemption Matrix*).
   - `sample_4.pdf`: missing `Section 22` (*Electronic Fund Transfer Limits and Cutoff Times*).
   - `sample_6.pdf`: missing **both** `Section 21` (*Zero Liability Fraud Policy & Reporting Timelines* — lives in Sec 5) and `Section 22` (*Video KYC Operating Standards & Technical Prerequisites* — lives in Sec 3).
   - Only `sample_5.pdf` has all 23 top-level body sections.
   - *Implication:* Strip the TOC completely; do not trust TOC titles for chunk metadata or retrieval.

2. **Literal Markdown syntax leaked into PDF text.**  
   - **Bold markers (`**...**`):** `sample_1.pdf` (9 occurrences, e.g. `**0.50% p.a.**`, `**1.00%**`, `**zero interest**`, `**I100 per month**`, `**I10**`, and `**NOT**` in Sec 22), `sample_2.pdf` (1: `**T+2 business days**`), `sample_6.pdf` (4: Video KYC hours, 12/24 months dormancy, helpline).
   - **Backticks (`` `...` ``):** `sample_5.pdf` (6 ticks wrapping `support@finbase.com`, `grievance.loans@finbase.com`, `cms.rbi.org.in`), `sample_6.pdf` (2 ticks wrapping `fraud-alert@finbase.com`).
   - **Markdown links (`[text](#anchor)`):** 23 per PDF (138 total), all in the page-1 TOC.
   - *Implication:* Clean `**` and `` ` `` during parsing so embeddings and BM25 tokens are clean (e.g., avoid `**zero` or `` `support@finbase.com` ``).

3. **Two subtly different wordings of the UPI daily limit across documents.**  
   - `sample_2.pdf` Sec 1: `"Up to ₹1,00,000 per calendar day across peer-to-peer (P2P) transfers."`
   - `sample_4.pdf` Sec 3: `"Daily cumulative limit of ₹1,00,000 with a maximum of 20 outbound transactions per rolling 24-hour window."`
   - *Implication:* Good candidate for a cross-document question in Phase 2 evaluation (`calendar day` vs `rolling 24-hour window` + 20-txn cap).

4. **Shorthand rupee notation (`₹1L`, `₹1.2L`, `₹5L`, `₹10L`, `₹1.5L/mo`).**  
   - Appears in `sample_3.pdf` Sec 21 (`I1.2L`, `I5L`), `sample_4.pdf` Sec 2 (`I1L`, `I10L`), and `sample_5.pdf` Sec 3 (`I1.5L/mo`).
   - *Implication:* Both our Phase 1 rupee-symbol restoration and our Phase 3 number verifier must normalize `L` / `lakh` forms alongside commas and `₹`.

5. **Minor GST wording inconsistency in `sample_4.pdf`.**  
   - `sample_4.pdf` Sec 3 specifies `₹21 + 18% GST` for ATM withdrawals beyond free quota; Sec 21 writes `₹21 + GST` (omits `18%`).

6. **Notice in `sample_1.pdf` Section 22 wording.**  
   - The last sentence of Section 22 says *"Customer support assistants must clearly state that these services are unsupported and unavailable in the FinBase knowledge base."* Treat as policy guidance, not prompt injection — our system should still return `status: "not_offered"` with the Section 22 citation (not `not_found`).

7. **Small typo/heading mismatch in `sample_5.pdf` FAQ.**  
   - All 6 PDFs have 100% synthetic `Standards N` / `Rule N` / `Clause N` / `Protocol N` / `Guideline N` tables with hundreds of sequential rows (e.g., `SAV-OPS-401`..`SAV-OPS-2004`). Collapsing those sections preserves unique facts while shrinking noise dramatically.

8. **Assignment `.docx` internal quirk.**  
   - `docs/AIML_Engineering_Assignment.docx` stores its body at `word/document2.xml` (not the standard `word/document.xml`), which only mattered for inspection.

9. **Environment note.**  
   - Local default `python` is 3.14.2, while `cpython-3.11.18` is available via `uv` and is now configured in `backend/.venv` (matching `AGENTS.md`).

---

## 4. Proposed Folder Structure

```text
finbase-rag/
├── AGENTS.md
├── .gitignore
├── .env.example
├── Dockerfile                  # Phase 5 (multi-stage, builds index at image build time)
├── render.yaml                 # Phase 5
├── README.md                   # Phase 6
├── docs/
│   ├── AIML_Engineering_Assignment.docx
│   ├── eval_seed.json
│   ├── DATA_AUDIT.md           # Phase 0 (this file)
│   ├── data_audit_raw.json     # Phase 0 raw metrics output
│   ├── DECISIONS.md            # Updated after every phase
│   ├── EVALUATION.md           # Phase 2 & 3
│   ├── INTERVIEW_QA.md         # Phase 6
│   └── video_script.md         # Phase 6
├── scripts/
│   ├── audit_data.py           # Phase 0
│   ├── audit_deep.py           # Phase 0
│   ├── audit_verify_details.py # Phase 0
│   ├── audit_tables_and_glyphs.py # Phase 0
│   ├── build_index.py          # Phase 1 & 2 (parse → chunk → dedup → index)
│   ├── eval_retrieval.py       # Phase 2 (ablation A–E, dev/test split, gate calibration)
│   └── eval_generation.py      # Phase 3 (deterministic + secondary LLM judge)
├── backend/
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── data/
│   │   └── sample_1.pdf … sample_6.pdf
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py           # Single source of truth for env vars & flags
│   │   ├── schemas.py          # Pydantic v2 models (Chat, Chunk, Citation, Health)
│   │   ├── ingestion/
│   │   │   ├── pdf_parser.py   # PyMuPDF span-aware text (ZapfDingbats→₹), TOC strip, md clean
│   │   │   ├── table_parser.py # Table extraction + cross-page header carry-forward
│   │   │   ├── chunker.py      # Structure-aware + naive 700/100 baseline
│   │   │   └── dedup.py        # Normalization + alias preservation (FAQ + Standards N)
│   │   ├── retrieval/
│   │   │   ├── indexer.py      # fastembed BAAI/bge-small-en-v1.5 + ChromaDB + BM25 pickle
│   │   │   ├── hybrid.py       # Dense + BM25 + RRF + soft category boost + diversity
│   │   │   ├── reranker.py     # Optional fastembed cross-encoder (behind config flag)
│   │   │   └── gate.py         # Calibrated relevance gate
│   │   ├── generation/
│   │   │   ├── llm_client.py   # Small interface + google-genai Gemini implementation
│   │   │   ├── prompts.py      # Grounded system prompt (data vs instructions, source priority)
│   │   │   ├── verifier.py     # Citation ID validation + number check (₹, commas, lakh, %)
│   │   │   ├── memory.py       # Bounded TTL per-conversation history + follow-up rewriter
│   │   │   └── service.py      # Orchestrator (retry once, safe fallback on error/429)
│   │   ├── api/
│   │   │   ├── routes.py       # POST /api/chat, GET /api/health, GET /api/sources/{chunk_id}, GET /api/eval
│   │   │   └── middleware.py   # IP rate limiting, structured latency/token logging
│   │   └── main.py             # FastAPI app + static frontend mount
│   └── tests/
│       ├── test_parser.py      # Font-aware rupee fix, TOC strip, md clean, malformed preservation
│       ├── test_tables.py      # Cross-page header carry-forward, FD table rows
│       ├── test_dedup.py       # FAQ 100→10 & Standards N collapse with aliases
│       ├── test_retrieval.py   # RRF, diversity, gate, baseline vs structured chunk size <= 512 tokens
│       ├── test_verifier.py    # Citation rejection & number normalization
│       └── test_api.py         # FastAPI tests with fake LLM (no real API calls)
├── data/
│   ├── processed/
│   │   ├── chunks.jsonl        # Phase 1 structured + deduped chunks
│   │   └── chunks_baseline.jsonl # Phase 1 naive 700/100 chunks
│   └── eval/
│       ├── eval_set.json       # Phase 2 (~50 questions, dev/test split)
│       ├── retrieval_results.json
│       └── generation_results.json
└── frontend/                   # Phase 4 (React + Vite + TypeScript)
```

---

## 5. Implementation Plan (Phases 1–7)

- **Phase 1 — Parsing & Chunking:** Implement `pdf_parser.py` (using **ZapfDingbats font-aware** `₹` restoration, NOT `\u25a0`), `table_parser.py` (header carry-forward across the 9 split tables, row-level sentences with column names), `chunker.py` (structure-aware + naive 700/100 baseline, prefix `"document > section"`, strict `<= 512` token assertion using the `bge-small-en-v1.5` tokenizer), and `dedup.py` (collapsing 600 FAQs → 60 and 87 duplicate `Standards N` sections → 6 with full section/code aliases). Write unit tests, inspect full text of loan foreclosure, FD rate table, savings slab, and 2FA chunks, and update `docs/DECISIONS.md`. Commit.
- **Phase 2 — Retrieval & Evaluation:** Build `fastembed` (`BAAI/bge-small-en-v1.5`) + ChromaDB + `rank-bm25` + RRF + soft category boost + diversity + optional reranker + relevance gate. Verify all 29 `eval_seed.json` items against the PDFs, extend to ~50 questions covering every required type, split dev/test **before** tuning. Run ablation **A → E**, calibrate `k` and gate threshold on dev only, record curve and failures in `docs/EVALUATION.md`. Commit.
- **Phase 3 — Grounded Generation:** Confirm available Gemini model on the API key, implement `google-genai` client behind a small interface, structured JSON output (`answered | not_offered | not_found | conflict | clarify`), server-built citations, number verification with single retry + safe fallback, follow-up rewriting with bounded TTL memory, prompt-injection defense. Run dev → fix root causes → run held-out test set **once** and report verbatim. Commit.
- **Phase 4 — API & UI:** Build FastAPI endpoints (`POST /api/chat`, `GET /api/health`, `GET /api/sources/{chunk_id}`, evaluation reader) + rate limiting + structured logging + API tests with fake LLM. Build React + Vite + TypeScript UI with mobile layout, source cards, visual statuses, and Evaluation page. Commit.
- **Phase 5 — Deploy:** Multi-stage `Dockerfile` (model & index baked at build time), `render.yaml`, local `--memory=512m` load test (20 requests, report peak RSS; drop reranker if tight), check current Render free-tier limits, provide click-by-click deploy instructions. Commit.
- **Phase 6 — Docs & Video:** Concise `README.md` (Mermaid diagram, setup, env vars, models, API examples, real numbers, data bugs found, trade-offs, limitations, future work), 5-minute timestamped video script, and `docs/INTERVIEW_QA.md` (30 codebase-grounded Q&As). Commit.
- **Phase 7 — Hostile Review:** Fresh review against every grading criterion, attack surface, and data edge case.
