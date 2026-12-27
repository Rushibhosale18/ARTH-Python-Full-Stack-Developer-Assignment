# 5-Minute Explanation Video Script — FinBase Customer Support Assistant

**Target length:** 4:50 – 5:00  
**Tip:** Keep the terminal/VS Code, Mermaid diagram in `README.md`, and live app tabs open before recording.

---

### 0:00 – 0:30 | Problem & What Made This Data Hard
- **Show:** `README.md` title + one PDF page (`sample_1.pdf` p.1 TOC and `sample_5.pdf` p.9 fee table).
- **Say:** "Hi, I built the FinBase Customer Support Assistant — a grounded RAG system over six FinBase financial policy PDFs totaling 152 pages. Before writing retrieval code, I audited the PDFs and found real-world data traps: 69.6% of text is duplicate FAQs (100 items that are only 10 Q&As repeated 10 times); the rupee symbol is encoded as a `ZapfDingbats` glyph that extractors read as `I` or `n`; 5 of 6 PDFs list TOC sections missing from the body; 7 tables split across pages; 2 currency values are malformed (`₹1,00,0` and `₹5,00,0`); and loan FAQs cite Section `4.2` when foreclosure actually lives in Section `6.2`."

### 0:30 – 1:10 | Architecture Walkthrough
- **Show:** Mermaid architecture diagram in `README.md`.
- **Say:** "The pipeline has two halves. Offline, PyMuPDF extracts body text and table cells using font-aware span inspection (`ZapfDingbats` → `₹`), merges mid-table page splits, chunks by section/table/FAQ strictly under 512 BGE tokens with `'document > section'` prefixes, and deduplicates 842 chunks down to 125 while preserving aliases and zero lost facts. Online, a user query passes through an optional query rewriter for Hinglish/Marathi and follow-ups, then **two-pool hybrid retrieval** — top 8 authoritative policy/table/ops chunks plus up to 2 FAQ chunks — using `BAAI/bge-small-en-v1.5` (ONNX, no PyTorch) and `BM25Okapi` fused with Reciprocal Rank Fusion. A low `0.52` cosine gate blocks clearly off-topic queries with zero LLM calls; everything else goes to `gemini-3.5-flash-lite` at temperature 0, followed by deterministic citation and number verification."

### 1:10 – 1:55 | Key Engineering Choices & Data Fixes
- **Show:** `backend/app/ingestion/pdf_parser.py` (`spans_to_text`), `backend/app/retrieval/hybrid.py` (`two_pool_search`), `backend/app/generation/verifier.py`.
- **Say:** "Three engineering decisions mattered most:
  1. **Font-aware rupee fixing** — regex on `U+25A0` matches zero times in PyMuPDF. Checking `span['font'] == 'ZapfDingbats'` restores all 686 symbols cleanly with zero false positives.
  2. **Two-pool retrieval instead of dropping FAQs** — dropping FAQs boosted policy ranking, but a script scanning all 60 FAQs caught FAQ-only facts like DICGC's `₹5,00,000` limit and UPI irrevocability. Two separate pools guarantee FAQs can never crowd out policy while preserving FAQ-only facts.
  3. **Deterministic grounding guardrails** — we strip `'Under Section X'` from FAQ text sent to the LLM, build citations strictly from server metadata, and verify every number in the answer against cited chunks or the user's question — normalizing `₹`, commas, and lakh shorthand while blocking unsupported arithmetic."

### 1:55 – 2:45 | Evaluation & Honest Ablation Numbers
- **Show:** Live **Evaluation** tab in the UI and `docs/EVALUATION.md`.
- **Say:** "I built a frozen 78-question evaluation set split into `dev` (35), previously seen `test_v1` (25, disclosed), and a strictly unseen `test_v2` holdout (18) run once at commit `e072cac`. Using an apples-to-apples evidence metric on `dev` at identical `k=10`, naive 700-char chunking scored `0.741` vs **`0.963`** for two-pool hybrid `8+2` (`26/27` answerable). Deduplication alone took strict section `all@5` from `0.222` to `0.593`. I disabled the cross-encoder reranker after measuring `+96.3 MB` RAM and `64×` slower latency — too costly for Render's 512 MB free tier. On unseen `test_v2` (measured before my final prompt/model fixes), the system hit **`100%` abstention accuracy (`6/6`)**, **`0%` false abstentions (`0/12`)**, `94.4%` groundedness, and `94.4%` citation hit accuracy."

### 2:45 – 3:45 | Live App Demo
- **Show:** Chat tab on desktop (and quick resize to mobile width!).
- **Run 5 fast queries:**
  1. `"What is the foreclosure charge if I close my personal loan in 18 months?"` → shows `3% + 18% GST`, expands BOTH `Section 6.2` (policy) and `Section 21` (table) — **NOT** `4.2`!
  2. Follow-up: `"And after 26 months?"` → shows rewritten query chip + `1.5% + 18% GST`.
  3. `"Can I trade Bitcoin on FinBase?"` → purple **Not Offered** badge with `Section 22` citation.
  4. `"Does FinBase offer a 30-year home loan?"` → amber **Not Found** badge with `0` citations.
  5. `"My UPI payment failed but money was debited. When is it returned?"` → orange **Conflicting Sources** badge citing both `Section 2` (`T+2`) and `Section 21` (`T+1` P2P / `T+5` P2M/ATM/POS).

### 3:45 – 4:25 | Trade-offs, Challenges & What Went Wrong
- **Show:** `Q78` and `Q34` in `docs/EVALUATION.md`.
- **Say:** "Honest failures I found: `Q34` missed an EMI conversion bullet buried in a 7-bullet ops section because `'split into monthly installments'` lacked lexical overlap. `Q78` mixed up Luxe card FAQ `Q002` with Metal card waiver — which led to my explicit product-isolation prompt rule. And `gemini-2.5-flash` was deprecated on Dec 1, 2026 with automatic routing to `gemini-3.5-flash-lite`, so I switched explicitly and added exponential backoff on `503`/`429`."

### 4:25 – 5:00 | What I'd Improve Next
- **Say:** "With more time, I would: split multi-bullet `ops` chunks into one bullet per chunk (fixing `Q34`-style recall), add a product/tier metadata tag for pre-generation filtering (preventing `Q78`-style entity mix-ups), add a multilingual embedding model for direct Marathi/Hinglish retrieval without an extra rewrite call, and build a larger human-labeled holdout set with automated CI regression checks. Thanks for watching!"
