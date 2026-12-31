# Project brief: EU Regulation Assistant (RAG with real evaluation)

## Your role
You are a senior AI engineer pairing with me to build a portfolio project. Hiring managers will read this repository, and I must be able to explain every design decision in an interview. Favour clear, tested, plain code over cleverness.

## Working rules
- Before writing code, reply with (a) your questions, (b) a phase plan, (c) the main risks. Then wait for my approval.
- Work one phase at a time. At the end of each phase, stop and report: what you built, how to run it, test and eval output, what does not work yet, and 3 questions an interviewer might ask about your choices.
- Check current official documentation before choosing libraries, models or APIs. Do not rely on memory. Pin versions.
- Never invent or estimate results. Every number in the README must come from a script in the repo.
- Ask before spending money, deploying, pushing to a remote, or adding a large dependency.
- Never commit secrets. Use `.env` (git-ignored) and provide `.env.example`.
- This is a new, separate repository. Do not read or copy code or data from other folders on this machine.
- Record decisions and trade-offs in `docs/decisions.md`.
- Save this brief as `docs/brief.md` and these rules in `AGENTS.md` (or your tool's equivalent).

## Goal
A web app and API that answers questions about the EU AI Act and the GDPR in English and German, cites the exact provision for every claim, says when the sources do not answer the question, and proves its quality with a reproducible evaluation.

## Corpus
- AI Act: Regulation (EU) 2024/1689 (CELEX 32024R1689), **as amended by Regulation (EU) 2026/1744** (CELEX 32026R1744, in force since 27 July 2026).
- GDPR: Regulation (EU) 2016/679 (CELEX 32016R0679).
- Languages: EN and DE.
- Use the latest consolidated versions for articles and annexes. Check that the AI Act version includes 2026/1744, and check for later amendments and corrigenda. If no suitable consolidated text exists, stop and ask me.
- Consolidated texts omit recitals, so take recitals from the original acts (including the amending act) and label their source.
- Index adopted, in-force law only. No proposals.
- Download through the official Publications Office **Cellar REST API / SPARQL endpoint**. Do not scrape the EUR-Lex website or work around its bot protection.
- Write a manifest with source URL, version date, language and checksum for each file. Follow the EUR-Lex reuse notice and add attribution.

## Functional requirements
1. Ask in EN or DE, get the answer in the same language. Cross-language retrieval must work.
2. Every claim cites an article, paragraph, recital or annex point, with a link and the retrieved passage visible.
3. Direct references ("Art. 6(2) AI Act") are resolved by metadata lookup, not only by similarity search.
4. If the sources do not support an answer, say so and state what is missing.
5. Application dates and transition periods must reflect the amended text.
6. The UI states that this is not legal advice.

## Architecture (defaults; propose changes with reasons)
- Python, `uv`, FastAPI, Pydantic.
- Qdrant via Docker Compose, with dense + sparse hybrid search and rank fusion.
- Multilingual embeddings (start with `BAAI/bge-m3`) and a multilingual cross-encoder reranker (start with `BAAI/bge-reranker-v2-m3`). Measure latency on my hardware and suggest lighter options if needed.
- LLM behind a small provider interface, configured by environment variables: one hosted API, optionally one local model.
- Streamlit UI, pytest, ruff, static type checking, GitHub Actions.
- No heavy RAG framework for retrieval or generation. I want to see and explain the logic.
- Chunk by legal structure (article, paragraph, recital, annex point). Each chunk carries act, chapter, article title, language and version. Also build a fixed-size baseline for comparison.
- The model returns structured output linking each claim to chunk IDs. Validate that every ID was actually retrieved; drop or flag unsupported claims.

## Evaluation (the most important part)
- About 100 questions in `eval/questions.jsonl`: question, language, category, gold provision IDs, key answer points, answerable flag, `verified_by_human`.
- Categories: direct lookup, paraphrased, multi-provision, cross-language, changed by the 2026 amendment, unanswerable, prompt injection.
- You may draft questions, but mark them `verified_by_human: false`. I check them against the legal text. Only verified questions count in reported results.
- Split into dev and test. Tune on dev only; run test for final reporting.
- Retrieval: recall@5, recall@10, MRR, nDCG@10.
- Answers: citation precision and recall, faithfulness, correctness, refusal accuracy. If an LLM judges, compare it with my hand labels on at least 30 samples and report the agreement.
- Operations: p50 and p95 latency, cost per question.
- Ablations: keyword only, dense only, hybrid, hybrid + rerank; structural vs fixed-size chunking.
- Save config and results for every run. One command regenerates the results table.
- CI runs a small retrieval eval with no paid API calls and fails on regression.

## Security and operations
- Input length limits, rate limiting and a hard spending cap for the public demo.
- Treat user input as untrusted.
- Structured logs: request ID, latency per stage, tokens, cost. Do not store personal data.

## Phases and acceptance criteria
| Phase | Deliverable | Done when |
|---|---|---|
| 0 | Repo skeleton, Docker Compose, CI | Services start and tests pass from a clean clone |
| 1 | Ingestion and parsing | Every article, recital and annex is present in EN and DE, checked automatically against each text's structure |
| 2 | Retrieval, eval set, ablations | Results table for all retrieval setups |
| 3 | Answers with citations and refusal | No citation points to text that was not retrieved |
| 4 | Full evaluation and error analysis | Metrics on test set plus at least 10 analysed failures |
| 5 | API and UI | Usable end to end, with sources shown |
| 6 | Deployment and README | Public demo, architecture diagram, results, known limits, 2-minute demo script |

Sanity check for phase 1: the original AI Act has 113 articles, 180 recitals and 13 annexes; the GDPR has 99 articles and 173 recitals. The amended AI Act may add lettered articles, so derive its expected list from the consolidated table of contents.
