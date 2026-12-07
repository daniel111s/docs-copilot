# docs-copilot

Production RAG over the Spring Boot 3.x reference docs, with hybrid search, reranking, cited answers, an eval gate in CI and a deploy to Google Cloud Run. The point of the project is measured quality, not features.

Scope is fixed in SCOPE.md. Do not work outside it.
[SCOPE.md](SCOPE.md)

## Stack

- Python 3.12, uv, FastAPI, pydantic v2, httpx
- Postgres 16 + pgvector (vectors) + tsvector (full-text), via psycopg 3
- Fusion: Reciprocal Rank Fusion (RRF)
- Reranker: Voyage AI `rerank-3` over plain httpx, same key as the embeddings. See docs/decisions.md
- LLM: every call goes through OpenRouter (plain httpx, one key) behind `generation/llm_client.py`, with a pinned provider per model. Answers: Gemini Flash-Lite (`LLM_*` settings). Eval judge: Qwen4 35B A3B, chosen by calibration against labelled answers (`JUDGE_*` settings). Direct Gemini and Anthropic clients stay as a fallback (`LLM_PROVIDER`, `JUDGE_PROVIDER`). llm-gateway (separate repo) comes later and will use OpenRouter as an upstream. See docs/decisions.md
- Embeddings: Voyage AI `voyage-4-lite` (1024 dims) over plain httpx, cached in Postgres by text hash. See docs/decisions.md
- Tracing: OpenTelemetry to Langfuse
- Tests: pytest, respx for HTTP mocks. Lint and types: ruff, mypy (strict)
- Infra lives in the separate repo `ai-platform-infra`. No Terraform in this repo

## Commands

- `uv sync`: install
- `docker compose up -d`: local Postgres with pgvector
- `uv run python -m docs_copilot.ingest.download [--tokenizer-only]`: download the pinned reference docs (HTML from docs.spring.io) into `data/raw` with `manifest.json`, and the embedding model's tokenizer into `data/tokenizer`. Network, free, about 1.5 min
- `uv run python -m docs_copilot.ingest --source data/raw [--reset]`: parse, chunk, embed and write the docs into the DB (`--reset` recreates the chunks table, the embedding cache stays). Sends texts that are not in the cache to the Voyage API (needs `VOYAGE_API_KEY`), so always ask before running
- `uv run python -m docs_copilot.ask "How do I ...?"`: answer one question from the command line (vector retrieval + LLM, prints cited sources, tokens and cost). Calls the Voyage and LLM APIs, so ask before running
- `uv run uvicorn docs_copilot.api.main:app --reload`: run the API locally
- `uv run pytest`: unit tests (no network, no paid APIs). Tests marked `integration` and `llm` are deselected by default
- `uv run pytest -m integration`: tests that need Postgres (`docker compose up -d` first)
- `uv run pytest -m llm`: tests that call real APIs. Calls paid APIs, always ask before running
- `uv run ruff check . && uv run ruff format .`: lint and format
- `uv run ruff format --check .`: format check without changing files (used in CI and in the definition of done)
- `uv run mypy src evals`: type check (strict)
- `uv run pre-commit run --all-files`: run all pre-commit hooks on the whole repo
- `uv run python -m evals.check_golden [path] [--db]`: check the golden file (format, and that every expected page and heading exists in `data/raw`; with `--db` also that every expected source matches an ingested chunk). Local files and database only, free
- `uv run python -m evals.find_sources "words"`: full-text search over the ingested chunks, shows pages and headings to use as expected sources. Local database only, free
- `uv run python -m evals.run_evals --variant <vector|hybrid|vector_rerank|hybrid_rerank> [--golden evals/golden/golden_v2.jsonl]`: retrieval evals on a golden set (default v1). Calls paid APIs, always ask before running
- `uv run python -m evals.check_thresholds [--base-ref origin/main]`: the eval gate: checks the latest reports against `evals/thresholds.yaml` and lists questions that got worse than on the base branch. Free, run in CI by `.github/workflows/evals.yml`
- `uv run python -m evals.build_calibration_set`: build the frozen calibration set from the answer reports, their run logs and the local database. Free
- `uv run python -m evals.label [--redo K07]`: label the calibration answers by hand (I run this, never Claude)
- `uv run python -m evals.calibrate [--rubric evals/rubrics/answer_v1.yaml] [--repeats 2]`: judge the calibration set and report Cohen's kappa against my labels. Calls paid APIs, always ask before running
- `uv run python -m evals.run_answer_evals --variant <...> [--golden ...] [--baseline evals/reports/answers_<variant>_golden_v2.json]`: answer evals (answer model + LLM judge) on a golden set (default v2), lists questions that changed against the baseline. Calls paid APIs, always ask before running

## Layout

```
src/docs_copilot/
  ingest/        # download, HTML parsing, heading-aware chunking, embedding, writing to DB
  db.py          # schema, chunk writes and embedding cache (psycopg)
  embeddings.py  # Voyage client: batching, rate limiting, retries
  retrieval/     # vector, full-text, RRF fusion, reranker
  generation/    # prompt building, LLM client (provider-neutral), citation parsing, answer pipeline
  ask.py         # command line: one question -> answer with sources
  api/           # FastAPI app, request/response models
  config.py      # settings via pydantic-settings, env vars only
  logging_setup.py, run_context.py  # JSON log events, run and request ids, runs/*.jsonl per command run
  telemetry.py   # OTel setup
tests/           # pytest tests. Markers: integration (needs Postgres), llm (paid API)
prompts/         # versioned prompt files: answer_v1.txt, judge_faithfulness_v1.txt, ...
evals/
  golden/        # golden.jsonl (v1, regression) and golden_v2.jsonl with v2_source/, frozen
  golden_set.py  # golden case format, loading and source checks
  check_golden.py, find_sources.py  # helpers for writing the golden set
  thresholds.yaml, check_thresholds.py  # the eval gate (agreed thresholds, changed only with my OK)
  run_evals.py   # retrieval evals
  rubrics/       # versioned judge rubrics (answer_v1.yaml), never edited once used
  calibration/   # answers_v1.jsonl + labels_v1.jsonl for judge calibration, frozen
  calibration_set.py, build_calibration_set.py, label.py, calibrate.py, agreement.py  # judge calibration, Cohen's kappa
  judge.py, answer_metrics.py, run_answer_evals.py  # answer evals with the LLM judge
  bootstrap.py   # paired comparison with BCa CI, copied from my MSc thesis repo
  reports/       # latest report per variant, committed
docs/
  architecture.md, failure-modes.md, decisions.md
data/
  raw/           # downloaded HTML pages + manifest.json (version, SHA-256 per page), not in git
  tokenizer/     # embedding model tokenizer, pinned by SHA-256 in config.py, not in git
.github/workflows/  # ci.yml, evals.yml, deploy.yml
.pre-commit-config.yaml
.env.example     # variable names only, never real values
Dockerfile
docker-compose.yml  # local Postgres with pgvector
```

## How to work with me

1. Start every task with a short plan: files to touch, approach, how it will be verified. Wait for my OK before writing code.
2. Write or update tests first, then the implementation.
3. Keep diffs small. One concern per change.
4. After a change, give me 3-5 bullets: what changed, why, and what I should check. I need to be able to explain every part of this code in an interview.
5. When you are unsure about a library API or version, say so and check the docs instead of guessing.

## Definition of done

A task is done only when all of these pass:

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy src evals`
- `uv run pytest`
- for changes to retrieval, prompts or generation: evals run and no metric drops below `evals/thresholds.yaml`, and no new per-question regressions without an explanation

If any step fails, fix it or report it. Do not report a task as done otherwise.

## Hard rules

- `evals/golden/golden.jsonl` is drafted by Claude, then reviewed and corrected by me case by case, then frozen by the commit that adds it. After that, never edit anything in `evals/golden/`. The same holds for `golden_v2.jsonl` and `evals/golden/v2_source/` once they are committed. New cases go to a new file (`golden_v3.jsonl`) and only when I ask.
- Never write human labels for judge calibration. I write those myself: labels written by a model would make Cohen's kappa compare a model with a model.
- `evals/calibration/answers_v1.jsonl` (built by `evals.build_calibration_set`) and `labels_v1.jsonl` (written only by `evals.label` from what I type) are frozen once committed. Never edit or regenerate them; a new set is `answers_v2.jsonl` with new labels.
- Never change SCOPE.md or `evals/thresholds.yaml` without my explicit OK.
- Prompts are versioned files. Never edit an existing prompt version, create `_v2`, `_v3` and switch the config.
- Do not add dependencies without a short entry in docs/decisions.md (what, why, alternatives).
- No secrets in code, config or tests. Secrets come only from env vars (`.env` locally, Secret Manager in the cloud). `.env` is never committed.
- Unit tests never call the network or paid APIs. Mock with respx or fakes. Real API tests carry `@pytest.mark.llm`. Tests that need Postgres carry `@pytest.mark.integration`.
- Always ask before running any command that calls a paid API: `pytest -m llm`, evals, benchmarks, scripts. No exceptions and no call-count threshold.
- Do not touch cloud infra. In this repo you may create and change `Dockerfile` and `.github/workflows/*.yml` (including `deploy.yml`). You must not create or change cloud resources: no Terraform, no `gcloud` commands that change configuration. If something needs a cloud change, describe it and I will do it in `ai-platform-infra`.

## Code conventions

- Type hints everywhere. No `Any` without a comment explaining why.
- pydantic v2 models at the API boundary and for config. Plain dataclasses inside the pipeline are fine.
- Async endpoints in FastAPI. HTTP calls via a shared `httpx.AsyncClient`.
- Deterministic where possible: temperature 0 for the judge, fixed seeds in evals.
- Every LLM call goes through `generation/llm_client.py` so tokens, cost and latency are recorded in one place.
- Log with the standard `logging` module through `log_event(logger, "event.name", field=value)` (`logging_setup.py`): JSON lines with `run_id` and `request_id` from context. Commands run inside `run_context.logged_run`, which writes `runs/*.jsonl` (not committed). Never log secrets; settings only through the allowlist in `run_context.py`. Add `trace_id` once tracing is in.
- Keep functions small and named after what they do. No clever one-liners in retrieval code.

## Domain rules

- Chunking: heading-aware, 400-800 tokens, ~10% overlap, never split code blocks or tables.
- Retrieval variant is chosen by config: `vector`, `hybrid` (vector + full-text + RRF), `vector_rerank` and `hybrid_rerank` (the reranker reorders the top 50 of vector or hybrid).
- Answers cite sources as `[1]`, `[2]` mapped to chunk ids. A cited id that was not in the context is a bug and must fail a test.
- When the context does not contain the answer, the model says so. It does not answer from general knowledge.

## Evals

- Retrieval: recall@5, MRR. Answers: faithfulness and correctness from an LLM judge with a YAML rubric.
- Results are stored per question, not only as averages. Compare with `evals/bootstrap.py` against the last report on `main`.
- A report lists questions that got worse, even when the average improved.

## Git

Branches
- Never commit to `main` directly. Every task gets its own branch: `DC-<X>-<short-name>`, e.g. `DC-2-ingestion`.
- Always uppercase `DC`. After the number: lowercase words separated by hyphens.
- `X` is the task number. A new task gets the next number. Check the last one with `git log --oneline -5` and `git branch -a`. If unsure whether something is a new task, ask.
- Start every branch from an up-to-date `main`: `git switch main && git pull && git switch -c DC-<X>-<short-name>`.

Commits
- Format: `[DC-X] - <type>: <short description>`
  Example: `[DC-1] - chore: init project with uv, CLAUDE.md and SCOPE.md`
- `<type>`: feat, fix, test, docs, refactor, chore.
- All commits on one branch use the same `DC-X` as the branch.
- One logical change per commit. The description says why, not only what. English only.
- Never commit generated files except `evals/reports/`.
- Never commit `.env`, `.venv/`, `CLAUDE.local.md` or anything with secrets.
- Do not add `Co-Authored-By` trailers to commit messages.

Pull requests
- Changes reach `main` only through a PR. Create it with `gh pr create`.
- PR title uses the commit format: `[DC-X] - <type>: <short description>`.
- PR description (English): what changed, why, how it was verified (commands run, eval results if retrieval, prompts or generation changed). Do not add a "Generated with Claude Code" line.
- Merge with squash only, then delete the branch: `gh pr merge --squash --delete-branch`.
- Do not merge a PR with failing checks. Do not merge without my OK.