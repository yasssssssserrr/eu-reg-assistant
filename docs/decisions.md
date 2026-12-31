# Architectural Decisions

This log records key design choices, constraints, and trade-offs as the project evolves so every choice can be explained clearly in an interview.

## ADR-001: Project constraints & local-first zero-budget baseline (2026-12-24)
- **Context:** Target budget is \$0 across development, evaluation, and public demo. Local workstation has AMD Ryzen 5 7500F (6C/12T), 32 GB RAM, NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), Docker Desktop, `uv` 0.13.8, and Ollama 0.40.22. Target hosting preference is AWS Free Tier.
- **Decision:**
  - Use a local LLM (via Ollama) behind a small provider interface for development and offline evaluation so iteration costs \$0. Keep the interface env-var configurable so a hosted API can be swapped in without changing retrieval or citation logic.
  - Keep Phase 0 dependencies minimal (FastAPI, Pydantic, `qdrant-client`, pytest, ruff, mypy) and defer heavy ML dependencies (`torch`, embedding/reranker packages) until Phase 2 after confirming hardware/packaging trade-offs.
- **Trade-offs & risks:**
  - Local 7B–14B models on 16 GB VRAM are fast and free, but may have weaker structured-output adherence or German legal nuance than frontier hosted models — Phase 3/4 evaluation will measure this directly.
  - AWS Free Tier compute (small RAM/CPU, no GPU) cannot host `bge-m3` + `bge-reranker-v2-m3` + a local LLM together inside a single micro instance. In Phase 6 we will need to revisit the exact AWS Free Tier architecture (e.g., Qdrant Cloud free tier + lightweight app host + free-tier hosted inference or quantized CPU embeddings) before deploying.

## ADR-002: Python 3.12 + `uv` with pinned exact versions (2026-12-24)
- **Context:** `uv` has Python 3.10–3.14 installed locally. Later phases will add ML inference libraries (embeddings, reranker, possibly CUDA/ONNX runtimes).
- **Decision:** Pin Python to `3.12` (`.python-version`, `requires-python = ">=3.12,<3.13"`) and pin exact package versions in `pyproject.toml` plus `uv.lock`, verified against PyPI JSON metadata on 2026-12-24.
- **Trade-offs:** Slightly behind Python 3.13/3.14, but avoids missing binary wheels for PyTorch/ONNX/CUDA in Phase 2 while retaining modern typing syntax.

## ADR-003: Qdrant via Docker Compose with `/dev/tcp` readiness probe (2026-12-24)
- **Context:** Official `qdrant/qdrant:v1.21.0` hardened images omit `curl`, `wget`, and `nc`, so a `curl`-based Docker Compose healthcheck fails out of the box.
- **Decision:** Pin `qdrant/qdrant:v1.21.0` and use a `bash -c` `/dev/tcp` HTTP probe against Qdrant's `/readyz` endpoint in `docker-compose.yml`.
- **Trade-offs:** Zero custom Dockerfile needed for Qdrant, while still checking actual `/readyz` HTTP 200 readiness rather than only a bare TCP port open.

## ADR-004: Static typing with `mypy` + linting/formatting with `ruff` (2026-12-24)
- **Context:** Need fast, deterministic lint, formatting, and static type checks in CI.
- **Decision:** Use `ruff==0.17.8` (lint + format check) and `mypy==2.5.0` in strict mode (`disallow_untyped_defs = true`, `warn_return_any = true`).
- **Trade-offs:** Strict typing adds a little upfront annotation work, but catches schema/metadata mismatches early across ingestion, retrieval, and citation validation.

## ADR-005: Cellar XHTML ingestion, 2026/1744 verification, and EN/DE canonical provision IDs (2026-12-24)
- **Context:** Need official EN & DE consolidated texts for AI Act (`32024R1689`, amended by `32026R1744`) and GDPR (`32016R0679`), plus recitals from original and amending acts, without scraping EUR-Lex HTML pages.
- **Decision:**
  - Discover latest consolidated CELEX versions dynamically via Cellar SPARQL (`https://publications.europa.eu/webapi/rdf/sparql`) and verify `32026R1744` is listed under `cdm:act_consolidated_consolidates_resource_legal` for `02024R1689-20260727`. Verified that the German-only corrigendum `32026R1744R(01)` (2026-09-29) is already consolidated in `02024R1689-20260727` DEU (`DOC_2`).
  - Download official CONVEX XHTML manifestations via Cellar REST content negotiation (`Accept: application/xhtml+xml`, `Accept-Language: eng|deu`) and parse with `lxml==6.2.1`. XHTML preserves semantic IDs (`art_*`, `anx_*`, `rct_*`, `cpt_*`) that map directly to clickable EUR-Lex URL fragments.
  - Normalize both English (`1.`, `1a.`) and German (`(1)`, `(1a)`) paragraph markers to a single **language-independent `provision_id`** (e.g. `ai_act:art_6:2`, `ai_act:rct_32026R1744:1`), achieving 100% 1-to-1 EN/DE parity across all 1,609 legal provisions.
  - Split long unnumbered definition/list articles (>2,500 chars with top-level grid-list items, such as AI Act Art. 3 and GDPR Art. 4) by point while prepending the article lead-in sentence so each chunk stays self-contained and within embedding length limits.
  - Build a character-based fixed-size overlapping baseline (`1200` chars, `200` overlap) that records `covered_provision_ids` per window for apples-to-apples Phase 2 retrieval ablations.
  - Track `data/manifest.json` and `data/processed/structure_report.json` in git while keeping `data/raw/` and `data/processed/*.jsonl` git-ignored and reproducible via CLI.
- **Trade-offs:**
  - XHTML parsing relies on CONVEX CSS classes (`no-parag`, `grid-list`, `modref`) rather than raw Formex XML (`fmx4`), which is simpler and gives direct EUR-Lex `#fragment` links, though any future CONVEX HTML changes would require updating parser selectors (caught automatically by `verify_completeness()`).
  - Keeping fixed-size baseline character-based avoids pulling a tokenizer dependency in Phase 1; chunk sizes are slightly larger in German due to longer compound words (740 vs. 661 AI Act baseline chunks).

## ADR-006: Hybrid Qdrant retrieval, GPU-benchmarked `bge-m3` + reranker, and zero-cost CI gate (2026-12-24)
- **Context:** Need bilingual (EN/DE) cross-language retrieval, direct citation metadata lookup, reproducible ablations (keyword, dense, hybrid, hybrid+rerank; structural vs. fixed-size), and a fast zero-cost retrieval regression test in GitHub Actions CI.
- **Decision:**
  - Put `torch==2.14.1` and `sentence-transformers==6.3.0` behind mutually exclusive `uv` extras (`ml-cuda` via `pytorch-cu130` for RTX 5060 Ti Blackwell, `ml-cpu` via `pytorch-cpu` for CPU-only hosts), keeping default `uv sync --locked` lightweight for CI.
  - Benchmarked `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` in `fp16` on the local NVIDIA RTX 5060 Ti (16 GB VRAM): query embedding p50 = `17.38 ms`, top-20 reranking p50 = `42.80 ms` / p95 = `47.35 ms`. Both stay as the local defaults (lighter/quantized alternatives will only be needed if deploying on CPU-only AWS Free Tier in Phase 6).
  - Use a deterministic pure-Python Unicode sparse encoder (sublinear TF `1 + ln(tf)` hashed to 31-bit indices) paired with Qdrant's built-in `Modifier.IDF` for sparse retrieval, fused with dense vectors via Qdrant native RRF (`Prefetch` + `Fusion.RRF`).
  - Resolve explicit EN/DE legal citations (`Art. 6(2) AI Act`, `Art. 17 Abs. 1 DSGVO`, `Annex III, point 1`, `Recital 10 of 2026/1744`) via deterministic regex + Qdrant metadata filter lookup ahead of vector search, and deduplicate EN/DE twin copies of the same `provision_id` so both languages don't occupy duplicate top-k slots.
  - Deduplicate credited gold provisions inside `ndcg_at_k` so overlapping fixed-size baseline windows hitting the same provision twice cannot artificially inflate nDCG above structural chunking.
  - Support both Docker Compose Qdrant (`QDRANT_URL=http://localhost:6333`) and local embedded Qdrant (`--qdrant-path data/qdrant_local`) with identical APIs, and run a deterministic zero-cost Qdrant `:memory:` retrieval regression test (`recall@5 >= 0.90`, `MRR >= 0.85`) on every CI push.
- **Trade-offs:**
  - Feature-hashed BM25-style sparse vectors avoid `FlagEmbedding`'s heavy dependency tree and need no external vocabulary file, at the cost of not using `bge-m3`'s learned lexical weights (though `bge-m3` dense + `bge-reranker-v2-m3` still capture semantic and cross-lingual matches).
  - All 100 questions in `eval/questions.jsonl` are initially marked `verified_by_human: false`; preliminary `dev` ablation runs must be clearly labeled until human verification is completed.

## ADR-007: Local Ollama JSON-Schema generation and deterministic citation verification (2026-12-24)
- **Context:** Need grounded EN/DE answers citing exact retrieved provisions, reliable refusal when sources do not support an answer, prompt-injection resistance, non-PII operational logs, and \$0 API spend.
- **Decision:**
  - Implement a minimal `LLMProvider` protocol using plain `httpx` (`OllamaProvider` using Ollama `/api/chat` native JSON Schema `format`, plus `OpenAICompatibleProvider` behind `LLM_PROVIDER` env var). Zero extra LLM SDK dependencies.
  - Enforce `RawGeneratedAnswer` Pydantic JSON schema requiring every factual claim to list explicit `chunk_ids`.
  - Run a deterministic post-generation validator (`verify_answer`) that strips any `chunk_id` not present in the retrieved set, drops any claim left without valid citations, and fails closed to a localized refusal if zero verified claims survive (or if the LLM returns invalid JSON).
  - Isolate untrusted query text and retrieved passages inside XML delimiters (`<user_question>`, `<retrieved_sources>`) with closing-tag sanitization.
  - Emit structured JSON logs with `request_id`, per-stage timings, token counts, cost, and dropped-citation counts — never logging user query text or PII.
- **Trade-offs:**
  - Local `qwen2.5:7b` costs \$0 and enforces schema cleanly via Ollama grammar constraints, but may be less nuanced than frontier hosted models on complex multi-provision legal reasoning or subtle refusals — Phase 4 evaluation will quantify this directly.

## ADR-008: Phase 4 evaluation discipline, deterministic metrics, and judge calibration (2026-12-24)
- **Context:** Need reproducible end-to-end answer quality metrics (citation precision/recall, faithfulness, correctness, refusal accuracy, latency, cost) without leaking `test` or trusting an uncalibrated LLM judge blindly.
- **Decision:**
  - Compute citation validity, provision-level citation precision/recall, language match, refusal accuracy (with TP/TN/FP/FN confusion matrix), and p50/p95 latencies deterministically in Python (`run_full_eval.py`).
  - Run an explicit structured-JSON LLM judge (`JudgeVerdict`) for `faithfulness` and `correctness`, export 30 stratified samples to `eval/human_labels_template.jsonl`, and compute percent agreement + Cohen's kappa (`judge_agreement.py`) once human labels are provided.
  - Keep `test` strictly untouched while `eval/questions.jsonl` has `verified_by_human: false`; run preliminary error analysis on `dev` only (`docs/error-analysis.md`).
  - Fixed a real judge bug discovered during `dev` error analysis: truncating cited excerpts at 900 chars hid the tail of long articles (`Art. 113`, `Art. 28(3)`) and produced false unfaithful verdicts — raised to 4,000 chars.
- **Trade-offs:**
  - Under the \$0 budget constraint, both generator and preliminary judge currently run on local `qwen2.5:7b`. `run_full_eval.py` explicitly flags `same_model_judge_warning: true` in saved JSON and rendered tables, supports `--judge-model <other_ollama_model>` to separate models, and requires human calibration on ≥30 samples before reporting final numbers.

## ADR-009: Phase 4 dev tuning (recital cap + title-in-body) & Phase 5 API/UI separation (2026-12-24)
- **Context:** Phase 4 error analysis showed narrative recitals crowding out binding articles in reranking (`q019`, `q040`, `q042`) and 7B models occasionally appending sub-item suffixes to `chunk_id`s (`q023`, `q068`). Phase 5 needs an end-to-end API + Streamlit UI with input limits, rate limiting, hard spend cap, and visible verified sources.
- **Decision:**
  - Cap recitals to at most 2 inside the top-k reranked results when binding statutory provisions exist (`_cap_recitals` in `qdrant_store.py`), place `Title:` explicitly inside `<source>` body text, and instruct verbatim `chunk_id` copying.
  - Keep FastAPI (`/health`, `/ask`, `/provision/{provision_id}`) cleanly separated from the Streamlit UI (`src/eu_reg_assistant/ui/app.py`, pinned `streamlit==1.69.0`), with thread-safe in-memory per-IP/global rate limiting and a hard UTC daily USD spend cap (`guardrails.py`) that blocks any paid provider when `MAX_DAILY_USD_SPEND=0.00`.
- **Trade-offs:**
  - In-memory rate limiter and spend tracker avoid adding Redis for a single-instance portfolio demo (marked with `shortcut:` comments to upgrade to Redis if scaling to multiple API workers).

## ADR-010: Multi-stage Docker packaging & AWS Free Tier constraints (2026-12-24)
- **Context:** Local development runs `bge-m3` + `bge-reranker-v2-m3` + Ollama `qwen2.5:7b` on an RTX 5060 Ti (16 GB VRAM) at \$0, whereas AWS Free Tier EC2 (`t3.micro`) provides 1 GB RAM and no GPU.
- **Decision:**
  - Ship a non-root `python:3.12-slim` + pinned `uv:0.13.8` `Dockerfile` accepting `ARG UV_EXTRA=""` (lightweight API/UI image without PyTorch for low-RAM hosts) or `UV_EXTRA=ml-cpu`, plus `docker-compose.yml` keeping Qdrant as default and `api` + `ui` under `--profile full`.
  - Document the exact AWS Free Tier split architecture (Qdrant Cloud free tier + lightweight EC2 container + env-swappable inference endpoint + hard daily spend cap) in `docs/deployment-aws.md` rather than claiming local 7B + `bge-m3` fits in 1 GB RAM.
  - Keep every metric in `README.md` generated automatically via `uv run python -m eu_reg_assistant.eval.render_results --write-readme README.md`.
- **Trade-offs:**
  - No live public URL is deployed yet under the \$0 / ask-before-deploying rule; the entire stack runs reproducibly locally and is deployment-ready once an AWS target and inference endpoint are approved.

## ADR-011: Google Research Glue UI design system & scoped Streamlit 1.69 CSS (2026-12-25)
- **Context:** Earlier warm-brown/terracotta/mustard theming caused visual fatigue, and global `p`/`*` CSS selectors clobbered Streamlit `1.69.0` button contrast (`data-testid="stBaseButton-primary"`). The user selected the `research.google` publication layout as the visual reference and requested both Dark and Light modes.
- **Decision:**
  - Reverse-engineered the public `research.google` Glue Material v27 stylesheet (`googleresearch.css`) into [`DESIGN.md`](../DESIGN.md) and [`src/eu_reg_assistant/ui/app.py`](../src/eu_reg_assistant/ui/app.py): monochrome Glue grey surfaces (`#121317` / `#18191d` / `#212226` dark; `#ffffff` / `#f8f9fc` / `#eff2f7` light), a single Google Blue accent (`#4fa0ff` dark / `#3279f9` light), regular-weight (`400`) `Google Sans Flex` headings, `16px` hairline cards, `9999px` monochrome pill CTAs, and the `offset-two-up` 2-column editorial rhythm for answers and refusals.
  - Scoped all CSS rules to explicit Streamlit `1.69.0` widget hooks (`stBaseButton-primary`, `stBaseButton-secondary`, BaseWeb inputs/popovers, tabs, expanders) and verified the UI automatically via `tests/test_ui.py` (`streamlit.testing.v1.AppTest`).
- **Trade-offs:**
  - Streamlit's internal `data-testid` attributes can shift across major releases; pinning `streamlit==1.69.0` in `pyproject.toml` and keeping `tests/test_ui.py` in CI guards against silent regressions.

## ADR-012: 3-pass VRAM-isolated offline evaluation harness & in-app Eval Review tab (2026-12-25)
- **Context:** Running `bge-m3` + `bge-reranker-v2-m3` (~2.5 GB VRAM) concurrently with 12B–14B local Ollama models (~8.5–9.5 GB VRAM) on a 16 GB RTX 5060 Ti caused Windows WDDM shared-memory thrashing during offline evaluation. Additionally, reviewing 100 draft questions and 30 blind judge calibration samples directly in raw JSONL is error-prone.
- **Decision:**
  - Refactored `run_full_eval.py` into three sequential passes (retrieve all → free CUDA cache → generate all → `OllamaProvider.unload()` via `keep_alive=0` → judge all) so each model owns VRAM cleanly without changing online serving behavior.
  - Moved the local-only human verification & blind calibration editor into a standalone `src/eu_reg_assistant/ui/eval_review.py` script (`uv run streamlit run src/eu_reg_assistant/ui/eval_review.py`) backed by atomic temp-file writes (`review_io.py`), keeping the public `ui/app.py` strictly read-only with zero repo file mutations.
- **Trade-offs:**
  - Slightly longer startup overhead per offline eval run (one extra model load/unload cycle) in exchange for predictable GPU latency on 12B–14B local models.

## ADR-013: Targeting system limitations — binding-law rerank priority, safe sub-point normalization, SQLite WAL guardrails, HTTP embeddings, and cross-family judging (2026-12-26)
- **Context:** Four engineering limitations remained after Phase 6: (1) non-binding recitals still occupied ranks #1–2 inside `top_k` and multi-paragraph sibling clauses (e.g., `Art. 83(4)` next to `Art. 83(5)`) missed the reranker pool; (2) `qwen2.5:7b` occasionally appended sub-point suffixes like `(c)` or `:1a` to retrieved `chunk_id`s, triggering false refusals (`q068`); (3) in-memory rate-limit and spend-cap state reset on process restart; (4) local PyTorch `bge-m3` did not fit inside 1 GB RAM AWS Free Tier containers; and (5) `dev` judging used the same `qwen2.5:7b` model as the generator.
- **Decision:**
  - Updated `_cap_recitals()` in `qdrant_store.py` to rank binding articles/annexes ahead of non-binding recitals inside `top_k` (keeping up to 2 recitals as trailing interpretive context while explicit recital lookups still pin at rank #1) and added single-scroll `MatchAny` `±1` sibling-paragraph expansion into the rerank pool. Measured `dev` retrieval jumped to **Recall@5=0.951, Recall@10=0.984, MRR=0.898, nDCG@10=0.908**.
  - Added strict `_resolve_retrieved_chunk_id()` in `grounding.py` that strips explicit sub-point suffixes (`(c)`, `:1a`) ONLY when the base `chunk_id` exists verbatim in `retrieved_by_id` (zero hallucinated/unretrieved IDs can pass; `q068` and `q023` resolved, lifting `dev` refusal accuracy to **0.980**).
  - Upgraded `SlidingWindowRateLimiter` and `DailySpendTracker` (`guardrails.py`) to optional stdlib `sqlite3` WAL mode (`GUARDRAILS_DB_PATH=data/guardrails.sqlite3`), making spend caps and rate windows restart-safe and multi-worker-safe on a single host with zero extra dependencies.
  - Added `EmbedderProtocol`, `OllamaEmbedder`, and `OpenAICompatibleEmbedder` (`EMBEDDING_PROVIDER=local|ollama|openai`, `ENABLE_RERANKER=true|false`, plus `QDRANT_API_KEY` passthrough in `make_qdrant_client`) so the lightweight no-PyTorch container runs hybrid search cleanly on low-RAM AWS Free Tier hosts.
  - Switched automated `dev` judging to independent cross-family `gemma3:12b` (`same_model_judge_warning: false`), while keeping human calibration on ≥30 labels mandatory before unlocking the `test` split.
- **Trade-offs:**
  - SQLite WAL shares state cleanly across workers on one host; horizontally scaling across multiple EC2 nodes still requires Redis/PostgreSQL.
  - `ENABLE_RERANKER=false` trades ~5–8 points of `Recall@5`/`nDCG@10` for <200 MB container RAM when no local GPU is available.

## ADR-014: Defense-in-depth deterministic AI Guardrails (`ai_guardrails.py`) (2026-12-27)
- **Context:** Relying solely on LLM system prompts for injection resistance, PII minimization, and numeric accuracy leaves gaps (e.g., `q095` mixed prompt injection caused a 7B over-refusal, pure attacks still burned GPU/API tokens, raw GDPR PII could reach external models, and subtle hallucinated fines/dates could slip past chunk-ID validation).
- **Decision:**
  - Built a plain, zero-dependency 3-layer deterministic guardrails module (`src/eu_reg_assistant/ai_guardrails.py`) wired into both `RAGPipeline` and `run_full_eval.py`:
    1. **Layer 1 — Input Guard (`inspect_input`):** Strips zero-width/bidi obfuscation (`NFKC`), redacts strict GDPR PII (`email`, `iban`, E.164 `phone`, Luhn-validated `payment_card`) without touching EU legal numbers, and runs bilingual EN/DE prompt-injection detection with two-tier action (**block** pure attacks pre-LLM at 0 tokens / \$0.00; **sanitize** mixed injection + legitimate question).
    2. **Layer 2 — Context Guard (`sanitize_context_text`):** Strips XML prompt-boundary tags (`<user_question>`, `<retrieved_sources>`, `<source>`, `<system>`) and neutralizes indirect injection directives in retrieved passages.
    3. **Layer 3 — Output Guard (`check_claim_safety` + `verify_answer`):** Enforces 0 unretrieved citations, language match, prompt-leakage & unauthorized legal-advice filtering, and deterministic cross-checking of monetary fines (normalized across EN/DE `million`/`Millionen`/`Mio.`), percentages, and statutory years (`2024`–`2039`) against each claim's cited passages.
  - Exposed a non-PII `GuardrailReport` on `VerifiedAnswer`, structured ops logs (`observability.py`), and the Streamlit UI status/telemetry strips.
  - Added an **optional NVIDIA NeMo Guardrails backend** (`GUARDRAILS_BACKEND=nemo`, pinned `nemoguardrails==0.25.0` under `[project.optional-dependencies] nemo`, `config/nemo/config.yml`, and lazy-loaded `nemo_guardrails.py`). When enabled, deterministic Layer-1 PII redaction and instant attack blocking still run first, followed by NeMo input rails (`rails.input=True`, `output=False`, `dialog=False`) to catch paraphrased jailbreaks without replacing structured JSON generation or deterministic citation/numeric verification.
- **Trade-offs:**
  - Deterministic guardrails remain the default (`<1 ms`, zero extra deps, fits `<200 MB` AWS Free Tier containers). Opting into `GUARDRAILS_BACKEND=nemo` adds semantic/Colang jailbreak coverage at the cost of one extra LLM input-check call per query and `onnxruntime`/`fastembed` dependencies.









