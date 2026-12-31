# AWS Free Tier Deployment Guide

This guide documents how to deploy the EU Regulation Assistant within AWS Free Tier constraints — and explicitly addresses the hardware trade-offs between the local RTX 5060 Ti workstation and a free-tier cloud host.

## Hardware reality check (why architecture changes on AWS Free Tier)

| Component | Local workstation (\$0) | AWS Free Tier EC2 (`t2.micro` / `t3.micro`, 1 GB RAM, no GPU) |
|---|---|---|
| Vector DB | Qdrant via Docker Compose or local disk | **Qdrant Cloud Free Tier** (1 GB managed cluster, \$0) — avoids running Qdrant in 1 GB EC2 RAM |
| Embeddings + Reranker | `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` (`fp16` on RTX 5060 Ti, ~4 GB VRAM) | Set `EMBEDDING_PROVIDER=openai` (or `ollama`) + `ENABLE_RERANKER=false` so the container runs hybrid dense+sparse search with **zero PyTorch RAM** (<200 MB) |
| LLM | Local Ollama `qwen2.5:7b` (~5 GB VRAM, \$0) | **No GPU on Free Tier.** Point `LLM_PROVIDER=openai` at an OpenAI-compatible free-tier inference endpoint (or set a strict `MAX_DAILY_USD_SPEND` cap) |
| API + UI | FastAPI (`:8000`) + Streamlit (`:8501`) | Runs comfortably in <300 MB RAM using the lightweight default `Dockerfile` (`UV_EXTRA=""`), with restart-safe SQLite WAL guardrails (`GUARDRAILS_DB_PATH`) |

## Step-by-step zero-dollar public demo setup

1. **Provision managed Qdrant (Free Tier):**
   - Create a free-tier cluster on Qdrant Cloud and copy its `QDRANT_URL` and `QDRANT_API_KEY`.
   - From your local workstation (with GPU), upload the pre-computed `bge-m3` + sparse index once:
     ```bash
     QDRANT_API_KEY=<secret> uv run python -m eu_reg_assistant.retrieval.qdrant_store \
       --qdrant-url https://<your-cluster>.cloud.qdrant.io
     ```
2. **Launch an AWS Free Tier EC2 instance (Ubuntu 24.04 LTS, `t3.micro`):**
   - Security Group inbound rules: allow TCP `22` (your IP only) and `443` (behind Caddy/Nginx reverse proxy) or `8501` (Streamlit only; keep `8000` bound to `127.0.0.1`).
3. **Configure `.env` on the EC2 host (never commit `.env`):**
   ```env
   APP_ENV=production
   QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
   QDRANT_API_KEY=<secret>
   EMBEDDING_PROVIDER=openai
   EMBEDDING_MODEL=BAAI/bge-m3
   ENABLE_RERANKER=false
   LLM_PROVIDER=openai
   OPENAI_BASE_URL=<your-compatible-endpoint>
   OPENAI_API_KEY=<secret>
   OPENAI_MODEL=<model-name>
   MAX_QUERY_CHARS=1000
   MAX_DAILY_USD_SPEND=0.00
   RATE_LIMIT_REQUESTS=15
   RATE_LIMIT_WINDOW_SECONDS=60
   GUARDRAILS_DB_PATH=data/guardrails.sqlite3
   ```
   > Note: With `MAX_DAILY_USD_SPEND=0.00`, `DailySpendTracker` blocks paid OpenAI calls (`HTTP 503`) by design. Raise `MAX_DAILY_USD_SPEND` (e.g. `1.00`) only when explicitly approving spend, or set an AWS Budget alarm at \$1.00.
4. **Build and run lightweight API + UI containers (`UV_EXTRA=""` skips PyTorch):**
   ```bash
   docker build -t eu-reg-assistant:lite .
   docker run -d --name eu-reg-api --env-file .env -p 127.0.0.1:8000:8000 eu-reg-assistant:lite
   docker run -d --name eu-reg-ui -e API_BASE_URL=http://127.0.0.1:8000 --network host \
     eu-reg-assistant:lite uv run --no-sync streamlit run src/eu_reg_assistant/ui/app.py --server.port=8501
   ```
5. **Verify before sharing the link:**
   - `curl http://127.0.0.1:8000/health` returns `{"status":"ok","qdrant":"ok"}`.
   - Test a 1,001-char query returns `422`, rapid bursts return `429`, and an out-of-scope query (e.g. CCPA) refuses cleanly.
   - Confirm no raw user queries appear in `docker logs eu-reg-api`.
