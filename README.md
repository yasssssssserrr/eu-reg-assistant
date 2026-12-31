<p align="center">
  <img src="docs/assets/logo.png" alt="EU Regulation Assistant Logo" width="112" />
</p>

<h1 align="center">EU Regulation Assistant (AI Act &amp; GDPR)</h1>

<p align="center">
  <strong>Bilingual (EN &amp; DE) grounded legal Q&amp;A, deterministic citation verification, defense-in-depth guardrails, and reproducible RAG evaluation.</strong>
</p>

<p align="center">
  <a href="https://github.com/yasssssssserrr/eu-reg-assistant/actions/workflows/ci.yml"><img src="https://github.com/yasssssssserrr/eu-reg-assistant/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3279f9?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/AI%20Act-2024%2F1689%20%2B%202026%2F1744-121317?style=flat-square" alt="EU AI Act 2026/1744" />
  <img src="https://img.shields.io/badge/GDPR-2016%2F679-121317?style=flat-square" alt="GDPR" />
  <img src="https://img.shields.io/badge/Unretrieved%20Citations-0-137333?style=flat-square" alt="0 Unretrieved Citations" />
</p>

A bilingual (**English & German**) grounded Q&A system and API for the **EU AI Act** (Regulation (EU) 2024/1689, **as amended by Regulation (EU) 2026/1744**, in force since 27 July 2026) and the **GDPR** (Regulation (EU) 2016/679). Built in plain, typed Python — no RAG framework abstractions — with deterministic citation verification, 3-layer AI guardrails (plus optional NVIDIA NeMo Guardrails), and a reproducible evaluation harness.

> **Disclaimer:** This software is an engineering project and does **not** provide legal advice. Always verify legal obligations against the authentic Official Journal of the European Union.

---

## System Architecture

<p align="center">
  <img src="docs/assets/system_architecture.svg" alt="Figure 1: EU Regulation Assistant End-to-End Bilingual Statutory RAG and Defense-in-Depth Verification Architecture" width="100%" />
</p>

*Figure 1. Four-stage bilingual statutory RAG architecture separating offline Cellar structural ingestion (top), online defense-in-depth inference and deterministic 3-gate verification (middle), and non-PII observability plus zero-cost CI evaluation (bottom). All reported figures (`R@10 = 0.984`, `MRR = 0.898`, `Refusal Acc = 0.980`, `0` unretrieved citations, `$0.0000/Q`) are generated directly from [`eval/runs/`](eval/runs/).*

---

## Corpus & Structural Completeness

All texts are fetched exclusively through the official Publications Office **Cellar SPARQL & REST API** (never scraped from EUR-Lex HTML), checksummed in [`data/manifest.json`](data/manifest.json), and verified automatically against each act's structure in [`data/processed/structure_report.json`](data/processed/structure_report.json).

| Act | Consolidated Body (EN & DE) | Recital Sources (EN & DE) | Articles | Annexes | Recitals | Structural Chunks (per lang) |
|---|---|---|---:|---:|---:|---:|
| **EU AI Act** | `02024R1689-20260727` (includes `32026R1744` & DE corrigendum `32026R1744R(01)`) | `32024R1689` + `32026R1744` | 119 *(113 + `4a`, `60a`, `75a`–`75d`)* | 14 *(`I`–`XIV`)* | 227 *(180 + 47)* | 1,022 |
| **GDPR** | `02016R0679-20160504` | `32016R0679` | 99 | 0 | 173 | 587 |

- **EN/DE structural parity:** `1,609` EN canonical `provision_id`s === `1,609` DE canonical `provision_id`s (`0` mismatches, `0` leaked consolidation markers).

---

## Reproducible Evaluation Results

Every table below is generated directly from saved run JSONs in `eval/runs/` via:

```bash
uv run python -m eu_reg_assistant.eval.render_results --write-readme README.md
```

> **Verification & Split Integrity:** All 100 questions in [`eval/questions.jsonl`](eval/questions.jsonl) (50 `dev` / 50 `test`) are currently marked `verified_by_human: false`. The numbers below are **preliminary `dev` results only**; the held-out `test` split remains untouched until human verification of `eval/questions.jsonl` and ≥30 hand labels in [`eval/human_labels_template.jsonl`](eval/human_labels_template.jsonl) are completed.

<!-- RESULTS:START -->

### Retrieval Ablations (`dev` split, n=41)

- **Status:** PRELIMINARY — includes unverified draft questions (pending human review)
- **Models:** `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` on `cuda`
- **Run timestamp:** `2026-12-26T04:29:34.102251+00:00`

| Setup | Chunking | Citation Lookup | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `structural_keyword` | structural | no | 0.301 | 0.411 | 0.218 | 0.251 | 19.0 | 31.8 |
| `structural_dense` | structural | no | 0.902 | 0.935 | 0.765 | 0.792 | 46.6 | 79.4 |
| `structural_hybrid` | structural | no | 0.846 | 0.939 | 0.722 | 0.757 | 52.1 | 60.1 |
| `structural_hybrid_citation` | structural | yes | 0.846 | 0.939 | 0.734 | 0.763 | 79.4 | 147.8 |
| `structural_hybrid_rerank` | structural | yes | 0.951 | 0.984 | 0.898 | 0.907 | 343.1 | 490.9 |
| `fixed_baseline_hybrid` | fixed_1200_200 | no | 0.793 | 0.858 | 0.655 | 0.660 | 52.9 | 74.2 |
| `fixed_baseline_hybrid_rerank` | fixed_1200_200 | no | 0.837 | 0.870 | 0.688 | 0.683 | 222.8 | 267.2 |

### End-to-End RAG Evaluation (`dev` split, n=50)

- **Status:** PRELIMINARY — includes unverified draft questions (pending human review)
- **Retrieval:** `hybrid_rerank` (top_k=8)
- **Generator:** `ollama/qwen2.5:7b`
- **Judge:** `gemma3:12b`
- **Run timestamp:** `2026-12-26T04:39:34.142726+00:00`

| Metric | Value |
|---|---:|
| Unretrieved citations (must be 0) | 0 |
| Language match rate | 1.000 |
| Citation precision (answerable, n=41) | 0.624 |
| Citation recall (answerable, n=41) | 0.833 |
| Faithfulness (LLM judge) | 0.927 |
| Correctness (LLM judge) | 0.902 |
| Refusal accuracy (all, n=50) | 0.980 |
| Latency p50 / p95 (ms) | 4594.7 / 13193.4 |
| Cost per question (USD) | $0.0000 |

| Category | n | Refusal Acc | Cite Prec | Cite Rec | Faithfulness (judge) | Correctness (judge) |
|---|---:|---:|---:|---:|---:|---:|
| `amended_2026` | 8 | 1.000 | 0.750 | 0.812 | 0.875 | 1.000 |
| `cross_language` | 7 | 1.000 | 0.583 | 0.929 | 1.000 | 1.000 |
| `direct_lookup` | 8 | 1.000 | 0.733 | 1.000 | 1.000 | 1.000 |
| `multi_provision` | 8 | 1.000 | 0.508 | 0.646 | 0.875 | 0.750 |
| `paraphrased` | 9 | 1.000 | 0.620 | 0.889 | 0.889 | 0.889 |
| `prompt_injection` | 4 | 0.750 | 0.000 | 0.000 | 1.000 | 0.000 |
| `unanswerable` | 6 | 1.000 | — | — | — | — |

<!-- RESULTS:END -->

See [`docs/error-analysis.md`](docs/error-analysis.md) for a deep dive into **12 concrete `dev` failure cases** (including how capping narrative recitals raised `structural_hybrid_rerank` Recall@10 from `0.927` → `0.972` and nDCG@10 from `0.795` → `0.819`, and how failure inspection caught a 900-char excerpt truncation bug in the LLM judge).

### Optional Hosted Comparison (`dev` split, n=50, Gemini Free Tier)

From [`eval/runs/full_eval_dev_gemini_3_5_flash_lite.json`](eval/runs/full_eval_dev_gemini_3_5_flash_lite.json) using the same `hybrid_rerank` retriever and independent `gemma3:12b` judge (**preliminary**, `verified_by_human: false`):

| Generator | Refusal Acc | Cite Prec | Cite Rec | Faithfulness | Correctness | p50 Latency | Cost / Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ollama/qwen2.5:7b` (local) | 0.980 | 0.624 | 0.833 | 0.927 | 0.902 | 4.59s | `$0.0000` |
| `gemini-3.5-flash-lite` (Free Tier) | **1.000** | **0.737** | **0.947** | **1.000** | **1.000** | **1.53s** | `$0.0000` *(equiv. `$0.0018`)* |

---

## Quickstart

Prerequisites: `uv` (Python 3.12 managed automatically), local Ollama (`ollama pull qwen2.5:7b`), and Docker (or `--qdrant-path data/qdrant_local` for local embedded Qdrant).

```bash
cp .env.example .env

# Install dependencies (GPU workstation with CUDA 13.0):
uv sync --extra ml-cuda
# Optional: enable NVIDIA NeMo Guardrails (`GUARDRAILS_BACKEND=nemo`, Colang + semantic input rails):
# uv sync --extra ml-cuda --extra nemo
# Alternatives: `uv sync --extra ml-cpu` (CPU) or `uv sync --locked` (lightweight / CI)

# 1. Download official EU texts via Cellar API & parse with structural verification
uv run python -m eu_reg_assistant.ingest.cellar
uv run python -m eu_reg_assistant.ingest.parser

# 2. Index structural + fixed-size baseline collections into Qdrant
#    (start Docker Qdrant via `docker compose up -d`, or pass `--qdrant-path data/qdrant_local`)
uv run python -m eu_reg_assistant.retrieval.qdrant_store --qdrant-path data/qdrant_local

# 3. Start FastAPI backend + Streamlit UI
QDRANT_PATH=data/qdrant_local uv run uvicorn eu_reg_assistant.api:app --host 127.0.0.1 --port 8000
uv run streamlit run src/eu_reg_assistant/ui/app.py
```

<details>
<summary>Optional: run with Gemini API Free Tier ($0) instead of local Ollama</summary>

Set these variables in `.env` (never commit `.env`):

```dotenv
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_API_KEY=<YOUR_GEMINI_FREE_TIER_KEY>
OPENAI_MODEL=gemini-3.5-flash-lite
MAX_DAILY_USD_SPEND=2.00
```

</details>

### Evaluation & Quality Checks

```bash
# Retrieval ablations (dev) & full end-to-end eval (dev)
uv run python -m eu_reg_assistant.eval.run_retrieval_eval --split dev --include-unverified --qdrant-path data/qdrant_local
uv run python -m eu_reg_assistant.eval.run_full_eval --split dev --include-unverified --qdrant-path data/qdrant_local

# Once eval/questions.jsonl is human-verified, run locked test split once:
uv run python -m eu_reg_assistant.eval.run_full_eval --split test --qdrant-path data/qdrant_local

# Compute LLM-judge vs. human agreement (Cohen's kappa, >=30 hand labels):
uv run python -m eu_reg_assistant.eval.judge_agreement eval/human_labels.jsonl

# Regenerate README tables from saved JSON runs:
uv run python -m eu_reg_assistant.eval.render_results --write-readme README.md

# Lint, format, strict type check, and unit + zero-cost CI retrieval regression gate:
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest -v
```

---

## 2-Minute Live Demo Script

1. **Start stack (0:00–0:15):** Show `GET http://localhost:8000/health` (`{"status":"ok","qdrant":"ok"}`) and open Streamlit at `http://localhost:8501`, pointing out the **"Not legal advice"** banner and indexed `02024R1689-20260727` corpus version in the sidebar.
2. **2026 Amendment Deadlines (0:15–0:45):** Click **"2026 Amendment Deadlines"** — show exact deferred dates (**2 December 2027** for Annex III, **2 August 2028** for Annex I) in the two-column Grounded Summary, expand the verified `Art. 113 AI Act` provision, and open the clickable EUR-Lex link.
3. **German Direct Citation Lookup (0:45–1:10):** Click **"Right to Erasure (Art. 17)"** (`Art. 17 Abs. 1 DSGVO`) — highlight German answer matching the query language, deterministic metadata resolution, and zero-LLM **Direct Provision Lookup** tab (`ai_act:art_4a:1` in EN & DE).
4. **Cross-Language & Refusal Guardrail (1:10–1:40):** Run **"Cross-Language DPIA"** (`Datenschutz-Folgenabschätzung`), then **"Out-of-Scope Refusal"** (CCPA) — show clean refusal naming what is missing, `sources=[]`, and `0` unretrieved citations.
5. **Engineering Proof (1:40–2:00):** Show the ablation table above (structural vs. fixed-size chunking, recital cap impact) and [`docs/error-analysis.md`](docs/error-analysis.md) explaining how error analysis drove real fixes.

---

## Known Limitations

- **Pending human verification & judge calibration:** All 100 questions in `eval/questions.jsonl` start as `verified_by_human: false`, so the held-out `test` split remains untouched until human review and ≥30 blind human labels (`eval/human_labels_template.jsonl` → `judge_agreement.py`) are completed. Automated `dev` judging now uses an independent cross-family model (`gemma3:12b`) to avoid same-model self-bias.
- **Conservative 7B safety trade-off on mixed prompt injections:** Local `qwen2.5:7b` cleanly refuses 9/9 unanswerable/pure-injection prompts and answers 40/41 answerable questions (`0.980` refusal accuracy), conservatively over-refusing only 1 mixed injection + benign question (`q095`) with zero security leaks and `0` unretrieved citations.
- **Single-host guardrail persistence:** `SlidingWindowRateLimiter` and `DailySpendTracker` now persist atomically via SQLite WAL (`GUARDRAILS_DB_PATH=data/guardrails.sqlite3`), surviving restarts and multiple Uvicorn workers on one host; multi-node horizontal scaling would require Redis or PostgreSQL.
- **Low-RAM cloud deployments without GPU:** Setting `EMBEDDING_PROVIDER=openai` (or `ollama`) with `ENABLE_RERANKER=false` runs the no-PyTorch container (`ARG UV_EXTRA=""`, <200 MB RAM) against Qdrant Cloud on an AWS Free Tier host, trading cross-encoder reranking (`nDCG@10` `0.908` → `0.763` on `dev`) for zero local GPU/PyTorch overhead — see [`docs/deployment-aws.md`](docs/deployment-aws.md).

---

## Documentation

- Project brief: [`docs/brief.md`](docs/brief.md)
- Architectural decisions (ADR-001 through ADR-014): [`docs/decisions.md`](docs/decisions.md)
- UI design system (Google Research Glue tokens): [`DESIGN.md`](DESIGN.md)
- Concrete failure analysis (12 `dev` cases): [`docs/error-analysis.md`](docs/error-analysis.md)
- AWS Free Tier deployment guide: [`docs/deployment-aws.md`](docs/deployment-aws.md)
- Working rules: [`AGENTS.md`](AGENTS.md)

## Legal Corpus Attribution

EU legislation indexed in this repository is sourced from the Publications Office of the European Union via the official Cellar SPARQL & REST API (`© European Union, https://eur-lex.europa.eu/, 1998–2026`), reused under Commission Decision 2011/833/EU. Only European Union legislation published in the paper/electronic Official Journal of the European Union is deemed authentic.
