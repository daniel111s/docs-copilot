# SCOPE: docs-copilot

This file is the contract for this project. Anything not listed under "In scope" is out of scope.
Changes only after the project is finished. New ideas go to "Later".

## Goal

A question-answering service over the Spring Boot reference documentation that returns
cited answers, with retrieval and answer quality measured on a frozen golden dataset
and enforced in CI. Deployed and publicly reachable.

## Budget

- Cloud: budget alert set before the first deploy.

## In scope

Data
- One corpus: Spring Boot reference documentation, one pinned version (set in config).
- English only (documents and questions).

Ingestion
- CLI command that loads the docs, chunks them and writes them to Postgres.
- Heading-aware chunking, 400-800 tokens, ~10% overlap, code blocks and tables never split.
- Embeddings in pgvector, full-text index in tsvector.

Retrieval (three variants, selected by config)
- `vector`: pgvector only
- `hybrid`: vector + full-text, fused with RRF
- `hybrid_rerank`: hybrid + reranker, top-5 to the model

Generation
- `POST /ask` returns an answer and a list of cited sources (`[1]`, `[2]` mapped to chunks).
- If the context does not contain the answer, the service says so.
- Prompts versioned as files.

Evaluation
- Golden dataset: 50 questions with expected answer and expected sources, drafted by Claude,
  reviewed and corrected by me case by case, frozen. Kept as a regression set.
- Golden dataset v2: questions written by Gemini without the docs plus reviewer additions
  marked by author, sources and expected answers drafted by Claude, reviewed by me, frozen.
- Retrieval metrics: recall@5, MRR, stored per question.
- Answer metrics: faithfulness and correctness from an LLM judge with a YAML rubric.
- Judge calibration: 50 answers labelled by me, Cohen's kappa before and after rubric changes.
- Paired comparison between variants with bootstrap CI.

Operations
- Tracing with OpenTelemetry to Langfuse: tokens, cost per query, latency.
- p50/p95 latency end-to-end and for retrieval.
- Deploy: one container on Cloud Run, Postgres with pgvector. Infrastructure in the separate repo
  `ai-platform-infra`.
- CI: lint, types, unit tests on every PR. Evals on PRs that touch retrieval, prompts or generation,
  blocking merge below thresholds.

Docs
- README with results, failure modes, cost and latency, "What I did not do and why".
- docs/failure-modes.md, docs/decisions.md, docs/architecture.md.

## Out of scope

- Multiple corpora, user uploads, multi-tenancy
- Chat history and multi-turn conversations
- Agentic RAG, query decomposition, self-correction loops
- Training or fine-tuning any model, including the reranker
- Authentication and user accounts
- Frontend (only if there is time left in the buffer week, as a separate decision)
- Languages other than English
- Kubernetes, multiple environments (prod only)

## Done when

- [ ] Public URL answers questions with citations
- [ ] README has the 3-variant table: recall@5, MRR, faithfulness, correctness
- [ ] README reports Cohen's kappa for the judge, before and after
- [ ] README reports cost per query and p50/p95 latency
- [ ] A PR with a deliberately broken prompt is blocked by CI and the report lists the worse questions
- [ ] docs/failure-modes.md has at least 3 real failures with how they were found and fixed
- [ ] I can explain every module without looking at the code

## Later (not now)