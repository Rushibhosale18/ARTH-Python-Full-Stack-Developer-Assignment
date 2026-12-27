# FinBase Customer Support Assistant (RAG)

**Live Demo:** [https://finbase-support-assistant-1qe5.onrender.com](https://finbase-support-assistant-1qe5.onrender.com)  
*Note: Hosted on Render's free tier — the first request after inactivity may take about a minute to wake up.*

Grounded FinTech customer-support assistant built over the 6 FinBase policy PDFs (`152` pages). Uses font-aware PDF/table extraction, alias-preserving deduplication, **two-pool hybrid retrieval** (`fastembed` ONNX + `BM25Okapi` via RRF), query rewriting for Hinglish/Marathi/follow-ups, deterministic citation & number verification, FastAPI, and a React + Vite + TypeScript UI.

> **Evaluation transparency:** Every number below comes from reproducible scripts in this repo. `test_v2` (`18` unseen questions) was run **once** at commit `e072cac` with `gemini-2.5-flash` **before** switching to `gemini-3.5-flash-lite` and adding backoff/isolation rules; it was **not** re-run afterward. Full details: [docs/EVALUATION.md](docs/EVALUATION.md) · [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) · [docs/DECISIONS.md](docs/DECISIONS.md).

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion (build time)"]
        PDF["6 FinBase PDFs (152 pp)"] --> Parse["PyMuPDF Font-Aware Parser<br/>(ZapfDingbats -> ₹, strip TOC & md)"]
        Parse --> Tbl["Table Extractor<br/>(merge page splits, row sentences)"]
        Tbl --> Chunk["Structure-Aware Chunker<br/>(<=512 BGE tokens, doc > sec prefix)"]
        Chunk --> Dedup["Deduplication + Aliases<br/>(842 -> 125 chunks, 0 facts lost)"]
        Dedup --> PIdx["Pool 1: Policy/Table/Ops<br/>(65 chunks: Chroma + BM25)"]
        Dedup --> FIdx["Pool 2: FAQ<br/>(60 chunks: Chroma + BM25)"]
    end

    subgraph Online["Online Query Pipeline (FastAPI)"]
        Q["User Query + History"] --> RW["Query Rewriter<br/>(Hinglish/Marathi/follow-ups,<br/>no invented numbers)"]
        RW --> Ret["Two-Pool Hybrid Search<br/>(bge-small-en-v1.5 + BM25 -> RRF k=60)<br/>8 Policy/Table/Ops + 2 FAQ"]
        PIdx --> Ret
        FIdx --> Ret
        Ret --> Gate{"Cosine Gate<br/>sim >= 0.52?"}
        Gate -- "No (off-topic)" --> NF["not_found (0 LLM calls)"]
        Gate -- "Yes" --> LLM["Gemini 3.5 Flash-Lite<br/>(temp=0, JSON, FAQ sec-refs stripped,<br/>backoff retry on 503/429)"]
        LLM --> Ver["Verifier<br/>(valid chunk_ids, metadata citations,<br/>number check, no unsupported math)"]
        Ver -- "Pass" --> Resp["Typed Response + Source Cards"]
        Ver -- "Fail (retry once)" --> FB["Safe Fallback<br/>(retrieved passages + notice)"]
    end
```

---

## Data Problems Found & How They Are Handled

Verified by [scripts/audit_data.py](scripts/audit_data.py) and documented in [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md):

1. **Corrupted rupee symbol (`ZapfDingbats`):** Raw PDF stream emits `/F3 (ZapfDingbats) (n)` — PyMuPDF decodes it as ASCII `I` (`686`×), `pdfplumber` as `n`, `U+25A0` appears `0`×. Fixed strictly by **font inspection** (`ZapfDingbats` → `₹`) in both body text and tables, preserving shorthand (`₹1L`, `₹1.5L/mo`) and leaving real letters untouched.
2. **Heavy duplication (`69.6%` FAQ text):** Each PDF has `100` FAQ items that are `10` Q&As × `10` copies, plus `14–17` repeated `Standards N` sections holding unique facts (`₹5,000` contactless limit, `14% p.a.` EMI rate, `₹2,000` 2FA threshold). Collapsed `842 → 125` chunks (**85.2% reduction**) with aliases preserved and **0 fact values lost** (tested).
3. **FAQ-only facts & wrong section citations:** Scanning all 60 FAQs ([scripts/find_faq_only_facts.py](scripts/find_faq_only_facts.py)) found facts missing from policy (`DICGC ₹5,00,000`, UPI irrevocability, P2P/P2M no fee, `Cards -> Controls` freeze path). Kept via **two-pool retrieval** so FAQs cannot crowd out policy. Loan FAQs cite `Section 4.1`/`4.2` when real body sections are `6.1`/`6.2` — fixed by stripping `"Under Section X"` from FAQ text sent to the LLM and building citations solely from parser metadata.
4. **Missing TOC sections & `EXT` annexures:** 5 of 6 PDFs list TOC sections absent from the body (`sample_1` Sec 21, `sample_2/3/4` Sec 22, `sample_6` Sec 21 & 22). TOC is stripped completely. `FDW-EXT-001` and `KYC-EXT-001..003` glued onto `Q100` are split into proper `ops` chunks.
5. **Cross-page split tables & malformed values:** 7 mid-table page splits are merged into single logical chunks keeping full page ranges (e.g., `sample_4` Sec 21 `pp. 8–9`). Malformed source values **`₹1,00,0`** (`sample_5` Sec 21) and **`₹5,00,0`** (`sample_4` `SAV-OPS-x03`) are preserved verbatim and flagged so the model never silently repairs them.
6. **Real policy conflicts:** UPI SLA (`T+2` vs `T+1` P2P / `T+5` P2M, ATM, POS), Luxe card fee waiver (`preceding membership year` vs `previous calendar year`), loan tenures (`PL-MICRO` includes `18` months; FAQ omits `18`), and loan stamp duty (`₹150–₹400` vs `₹150–₹350`) surface both values with both citations (`status: "conflict"`).

---

## Stack & Models

- **Embeddings:** `fastembed` (ONNX, no PyTorch) with `BAAI/bge-small-en-v1.5` (`384`-dim, `<= 512` tokens).
- **Vector Store & Lexical Search:** `ChromaDB` (cosine, `anonymized_telemetry=False`) + `rank-bm25` (`BM25Okapi`) fused via Reciprocal Rank Fusion (`k = 60`).
- **Reranker:** Optional `Xenova/ms-marco-MiniLM-L-6-v2` behind `RERANK_ENABLED=false` (disabled after measuring `+96.3 MB` RSS and ~`64×` slower latency for minimal dev gain).
- **LLM:** `gemini-3.5-flash-lite` via `google-genai` SDK (`temperature=0.0`, JSON mode, SHA-256 disk cache, exponential backoff on `503`/`429`). Swappable behind `LLMClient`.
- **Backend / Frontend / Deploy:** Python 3.11, FastAPI, Pydantic v2, React 19 + Vite + TypeScript, multi-stage Docker (`render.yaml` for Render free tier).

---

## Local Setup

```bash
# 1. Backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment (never commit .env)
cd ..
cp .env.example .env
# Add GEMINI_API_KEY in .env

# 3. Build chunks (already committed at data/processed/chunks.jsonl) & index
python scripts/build_index.py

# 4. Build frontend & run single-URL server
cd frontend && npm install && npm run build && cd ..
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (includes both **Chat** and **Evaluation** tabs).  
Run tests and lint:
```bash
pytest -c backend/pytest.ini backend/tests -v
ruff check backend/app backend/tests scripts
```

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Gemini API key (server-side only, never committed) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Active Gemini model ID |
| `LLM_MIN_INTERVAL_S` | `4.5` | Minimum delay between uncached LLM calls (free-tier throttle) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | `fastembed` ONNX embedding model |
| `POLICY_POOL_K` | `8` | Pool 1 (`policy`/`table`/`ops`) chunk count |
| `FAQ_POOL_K` | `2` | Pool 2 (`faq`) chunk count |
| `RERANK_ENABLED` | `false` | Optional cross-encoder flag |
| `RELEVANCE_THRESHOLD` | `0.52` | Top-1 cosine gate for clearly off-topic queries |
| `REWRITE_ENABLED` | `true` | Enable Hinglish/Marathi & follow-up query rewriting |

---

## API Endpoints

- `GET /api/health` — readiness, chunk counts, active model, `llm_configured`.
- `POST /api/chat` — body `{"question": "...", "conversation_id": "optional"}` (validated `1–1000` chars, IP rate-limited `30/min`). Returns `{status, answer, citations[], rewritten_query, retrieval_relevance, fallback_used, latencies, tokens}`.
- `POST /api/chat/reset` — body `{"conversation_id": "..."}` clears bounded TTL history.
- `GET /api/sources/{chunk_id}` — full chunk metadata and text (`404` if unknown).
- `GET /api/suggestions` — curated sample questions by category.
- `GET /api/eval` — saved retrieval & generation evaluation JSON for the UI Evaluation page.

```bash
curl -s http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the foreclosure charge if I close my personal loan in 18 months?"}'
```

---

## Evaluation Results

### Retrieval Ablation on `dev` (`35` Qs: `27` ans / `8` unans, apples-to-apples evidence metric)
| Config | k (pol+faq) | ev_hit | ev_all | ev_rec | ev_MRR | sec_all | multi_all | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_baseline_dense_k5` | 5 | 0.926 | 0.704 | 0.821 | 0.859 | N/A | N/A | 10.5 |
| `A_baseline_dense_k10` | 10 | 0.963 | 0.741 | 0.858 | 0.864 | N/A | N/A | 10.6 |
| `B_struct_nodedup_dense_k5` | 5 | 0.852 | 0.667 | 0.765 | 0.852 | 0.222 | 0.000 | 11.1 |
| `C_dedup_single_dense_k5` | 5 | 0.926 | 0.815 | 0.876 | 0.864 | 0.593 | 0.273 | 11.2 |
| `D_dedup_single_rrf_k5` | 5 | 0.926 | 0.852 | 0.895 | 0.852 | 0.778 | 0.636 | 11.9 |
| **`TP_D_two_pool_rrf_8_2`** | **10 (8+2)** | **0.963** | **0.963** | **0.963** | 0.847 | **0.926** | **0.909** | **23.4** |

### End-to-End Generation
| Metric | `dev` (`gemini-3.5-flash-lite`, *after fixes*) | `test_v2` (`gemini-2.5-flash`, *run ONCE at `e072cac`, before fixes*) |
|---|---:|---:|
| `answer_correctness` | **24/27 (88.9%)** | **10/12 (83.3%)** |
| `status_accuracy` | **33/35 (94.3%)** | **16/18 (88.9%)** |
| `groundedness_deterministic` | **35/35 (100.0%)** | **17/18 (94.4%)** |
| `citation_hit_accuracy` | **34/35 (97.1%)** | **17/18 (94.4%)** |
| `citation_all_accuracy` | **34/35 (97.1%)** | **16/18 (88.9%)** |
| `abstention_accuracy` | **8/8 (100.0%)** | **6/6 (100.0%)** |
| `false_abstention_rate` | **1/27 (3.7%)** | **0/12 (0.0%)** |
| `fallback_count` / `retry_count` | `0` / `0` | `1` (`503`) / `1` |
| `latency_p50` / `p95` *(incl. throttle)* | `5.2s` / `9.8s` | `4.9s` / `7.2s` |

---

## Trade-offs, Limitations & Future Work

- **Trade-offs:** Disabled reranker (`+96.3 MB` RAM, `64×` slower) to stay lean for `512 MB` hosts; low cosine gate (`0.52`) prioritizes zero false abstentions over blocking in-domain unsupported queries (handled by LLM `not_found`).
- **Known limitations:**
  - `Q34` misses an EMI conversion bullet buried inside a 7-bullet `ops` section (`"split into monthly installments"` vs `"EMI conversion"`).
  - Pre-fix `test_v2` had a Luxe-vs-Metal entity mix-up (`Q78`) and a `503` fallback (`Q65`); new prompt isolation and backoff rules were validated on `dev` only to keep `test_v2` strictly single-use.
  - Docker `--memory=512m` container runtime test was **untested** locally (Docker CLI not installed on this Windows host); Python RSS measured during indexing was `243.2 MB` with embedder loaded (before ChromaDB held all 5 ablation indices).
  - Free-tier cold starts on Render sleep idle containers after ~15 min.
- **Future work:** Split multi-bullet `ops` chunks into per-bullet chunks; tag chunks by card tier/product for pre-generation filtering; add multilingual embeddings for direct Hinglish/Marathi retrieval; run automated CI eval regression checks and Docker memory profiling.
