# Stage 1: Build React + Vite + TypeScript frontend
FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.11 runtime with pre-downloaded ONNX embedding model & built index
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend \
    FASTEMBED_CACHE_PATH=/app/model_cache \
    RERANK_ENABLED=false \
    LLM_MODEL=gemini-3.5-flash-lite \
    POLICY_POOL_K=8 \
    FAQ_POOL_K=2 \
    RELEVANCE_THRESHOLD=0.52 \
    PORT=8000

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/app ./backend/app
COPY data/processed/chunks.jsonl ./data/processed/chunks.jsonl
COPY data/eval ./data/eval
COPY scripts/build_index.py ./scripts/build_index.py
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Pre-download BAAI/bge-small-en-v1.5 and build the two-pool ChromaDB + BM25 index at image build time
# (no persistent disk required on Render free tier).
RUN mkdir -p /app/model_cache && python scripts/build_index.py

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
