# Interview Q&A — FinBase Customer Support Assistant (20 Questions)

Short, plain-language answers grounded directly in this codebase.

---

**1. Why not just use fixed-size 700-character chunking?**  
Fixed-size splitting cuts right across tables, policy bullets, and FAQ pairs. On `dev` at identical `k=10`, naive 700/100 chunking scored **`ev_all = 0.741`** vs **`0.963`** for structure-aware two-pool hybrid retrieval — a `+0.222` gain.

**2. How did you fix the corrupted rupee symbol (`₹`)?**  
Raw PDF inspection showed ReportLab emitted `/F3 (ZapfDingbats) (n)` before amounts — PyMuPDF extracts it as ASCII `I` (686 times), `pdfplumber` as `n`, and `U+25A0` appears zero times. Checking `span["font"] == "ZapfDingbats"` in `spans_to_text()` restores every `₹` (including `₹1L`, `₹1.5L/mo`) in both body text and tables with zero false positives on real letters.

**3. Why did you deduplicate before indexing?**  
Each PDF has 100 FAQs that are only 10 Q&As repeated 10 times, plus 14–17 copied `Standards N` sections. Without dedup, `sec_all@5` collapsed to **`0.222`** on `dev` because copies flooded top-5. Dedup shrank `842` chunks to **`125`** (**85.2%** reduction) with **0 fact values lost** (verified by unit test).

**4. Why not delete the repeated `Standards N` sections?**  
They hold unique facts found nowhere else — e.g., card contactless limit (`₹5,000`), EMI conversion (`14% p.a.` above `₹2,500`), 2FA threshold (`₹2,000`), and liquid fund instant redemption (`₹50,000/day`). We collapse duplicates into 1 chunk and keep merged section numbers and codes as aliases.

**5. Why didn't you drop FAQs from the index completely?**  
A script (`scripts/find_faq_only_facts.py`) proved FAQs hold facts missing from policy: DICGC's `₹5,00,000` deposit insurance limit, UPI irrevocability, no P2P/P2M UPI fee, and per-card `Cards -> Controls` freeze/unfreeze steps. Dropping FAQs would lose those answers.

**6. How does two-pool retrieval solve the FAQ problem?**  
`two_pool_search()` retrieves Pool 1 (top `8` `policy | table | ops` chunks) and Pool 2 (top `2` `faq` chunks) separately, returning `policy_hits + faq_hits`. FAQs can never crowd out policy, FAQ-only facts stay reachable, and policy always outranks FAQ on conflicts.

**7. Why use `fastembed` (`BAAI/bge-small-en-v1.5`) instead of SentenceTransformers + PyTorch?**  
PyTorch alone blows past Render's `512 MB` free-tier RAM limit. `fastembed` runs quantized ONNX (`~135 MB` delta for the embedder), fits comfortably in memory, and uses no GPU.

**8. Why enforce a `<= 512`-token chunk limit?**  
`BAAI/bge-small-en-v1.5` silently truncates inputs longer than 512 tokens, dropping facts at the end of a chunk. Every chunk (including its `"document > section"` prefix) is checked against the real BGE tokenizer (`max=458`, `>512=0`).

**9. How does BM25 + dense RRF beat dense-only search?**  
Dense embeddings capture meaning (`"break deposit early"`), while `BM25Okapi` catches exact tokens like `₹1,000`, `18%`, `T+2`, `U69`, and `720`. Reciprocal Rank Fusion (`1 / (60 + rank)`) combines both without fragile score normalization.

**10. Why did you disable the cross-encoder reranker?**  
On `dev`, `TP_D_two_pool_rrf_8_2` already hit `26/27` (`0.963`) `ev_all` and `25/27` (`0.926`) `s_all` at `22.3 ms` p50. In baseline measurements, loading `Xenova/ms-marco-MiniLM-L-6-v2` added **`+96.3 MB` RSS** and made queries **~64× slower**, risking OOM on 512 MB RAM. It remains behind `RERANK_ENABLED=false`.

**11. Why did you set the relevance gate threshold to `0.52` instead of `0.71`?**  
A `0.71` threshold maximized balanced accuracy on a tiny unanswerable sample, but blocked **44–46%** of real Hinglish/paraphrased answerable queries while still letting `"30-year home loan"` (`0.7165`) pass. `0.52` blocks clearly off-topic queries (`weather`, `quicksort`, `butter chicken`, `IPL`, `Japan`) with **`0%` false abstentions**, while in-domain unsupported questions flow to the LLM's `not_found`.

**12. How do you handle the wrong section numbers inside loan FAQs (`4.2` instead of `6.2`)?**  
Two layers: (1) `strip_faq_section_refs()` removes `"Under Section X"` / `"[Reference ...]"` from FAQ text sent to the LLM; (2) the backend rejects any LLM-invented `chunk_id` and builds citations exclusively from PDF body-heading metadata (never TOC or FAQ text).

**13. How do you prevent hallucinated numbers and unsupported math?**  
`verifier.py` extracts every numeric/currency/`%`/`T+N` token from the answer, normalizes `₹`/commas/lakh (`₹1.2L` ↔ `₹1,20,000`), and requires each number to exist in a cited chunk **or** the user's question. Malformed tokens (`₹1,00,0`, `₹5,00,0`) keep distinct canonical keys so silent repairs fail. Failed checks trigger 1 retry, then a safe fallback.

**14. What is the difference between `not_offered` and `not_found`?**  
`not_offered` means the documents **explicitly exclude** the service (e.g., Bitcoin, farmland loans, intraday tips, chit funds in `sample_1` Section 22) and includes a citation. `not_found` means the topic is absent (e.g., 30-year home loan, car loan) and returns no citations.

**15. How do you handle conflicting sources?**  
Prompt rules compare prose policy, schedule tables, and FAQs for the **same product/tier/scenario**. When they disagree (e.g., UPI `T+2` vs `T+1`/`T+5`, Luxe membership vs calendar year, loan `18` months, stamp duty `₹150–₹400` vs `₹150–₹350`), the model sets `status: "conflict"`, states both values, notes policy outranks FAQ, and cites both chunks.

**16. How do you defend against prompt injection?**  
Retrieved documents and the user question are fenced inside `<retrieved_documents>` / `<user_question>` as untrusted data. The system prompt explicitly instructs the model to ignore override instructions, refuse fake values, and still answer the underlying FinBase policy question with citations.

**17. How do follow-ups and Hinglish/Marathi queries work?**  
When history exists or Hinglish/Marathi/non-ASCII markers appear, `rewriter.py` rewrites the query into standalone English **before** retrieval and gating, logging both original and rewritten text. A deterministic guard rejects any rewrite that introduces numbers absent from the user query or history.

**18. Why did you switch from `gemini-3.8-flash` to `gemini-2.5-flash` to `gemini-3.5-flash-lite`?**  
`gemini-3.8-flash` took `58–109s` per query with default thinking enabled. `gemini-2.5-flash` (`thinking_budget=0`) ran in `1.3–1.9s`, but official docs showed it was deprecated on Dec 1, 2026 (auto-rerouted to `gemini-3.5-flash-lite`). We switched explicitly to `gemini-3.5-flash-lite` and added exponential backoff on `503`/`429`.

**19. How did you keep your evaluation honest?**  
Splits were frozen and committed **before** tuning. When `test_v1` was inspected during the baseline run, I disclosed it as seen and froze a fresh unseen `test_v2` (18 Qs) holdout run **once** at `e072cac`. All fixes afterward ran on `dev` only, and `test_v2` was not re-run.

**20. How is the app deployed without a persistent disk?**  
The multi-stage `Dockerfile` builds the React frontend, pre-downloads `BAAI/bge-small-en-v1.5`, and builds the two-pool ChromaDB + BM25 index during `docker build`. FastAPI serves both `/api/*` and the built frontend on one URL, with `GEMINI_API_KEY` supplied only via environment variables.
