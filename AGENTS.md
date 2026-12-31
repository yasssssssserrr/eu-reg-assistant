# Working rules (AGENTS.md)

These rules govern all work in this repository.

## Engineering style
- Favour clear, tested, plain code over cleverness. Every design decision must be explainable in an interview.
- No heavy RAG frameworks (e.g., LangChain, LlamaIndex) for retrieval or generation — keep the pipeline explicit and inspectable.
- Check current official documentation before choosing libraries, models, or APIs. Do not rely on memory. Pin exact versions.
- Record every non-trivial architectural decision and trade-off in `docs/decisions.md`.

## Workflow
- Work one phase at a time (see `docs/brief.md`).
- At the end of each phase, stop and report:
  1. What was built
  2. How to run it
  3. Test and eval output
  4. What does not work yet
  5. Three questions an interviewer might ask about the choices made
- Never invent or estimate results. Every metric in `README.md` must come from a script in this repo.
- Ask before spending money, deploying, pushing to a remote, or adding a large dependency.

## Security, secrets, and isolation
- Never commit secrets. Load secrets from `.env` (git-ignored) and document keys in `.env.example`.
- Treat all user input (and retrieved external text) as untrusted.
- Never store personal data in logs.
- This is a standalone repository. Do not read or copy code or data from other folders on this machine.

## Legal corpus & evaluation integrity
- Fetch EU legal texts only through the official Publications Office Cellar REST API / SPARQL endpoint. Never scrape EUR-Lex HTML pages or bypass bot protection.
- Index adopted, in-force law only. Record source URL, version date, language, and SHA-256 checksum in a manifest, and preserve EUR-Lex reuse attribution.
- Mark drafted evaluation questions `verified_by_human: false`. Only human-verified questions count in reported results.
- Tune on `dev` only; run `test` only for final reporting.
