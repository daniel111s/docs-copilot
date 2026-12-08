# Architecture

How a question becomes a cited answer, module by module, and how the index behind it is built.
The README has the picture; this page names the code. Every choice listed here has its reasons
and the alternatives in [decisions.md](decisions.md).

## Two paths

- **Offline (ingest):** run by hand when the docs version changes. Downloads the Spring Boot
  3.5 reference docs, cuts them into chunks, embeds them and writes them to Postgres.
- **Online (ask):** every question. Finds the chunks, asks the model, checks the citations.

Both share one table, `chunks`, and the same embedding model (Voyage `voyage-4-lite`, 1024
dimensions), so questions and chunks live in the same vector space.

## Offline: building the index

| Step | Module | What it does |
|---|---|---|
| Download | `ingest/download.py` | Fetches the pinned HTML pages from docs.spring.io into `data/raw`, with `manifest.json` (version and SHA-256 of every page), and the tokenizer into `data/tokenizer` |
| Verify | `ingest/pipeline.py` (`load_manifest`, `read_verified_page`) | Refuses a page whose checksum or version does not match the manifest |
| Parse | `ingest/html_parser.py` | Turns a page into headings, paragraphs, code blocks and tables; removes NUL characters (failure mode 1) |
| Chunk | `ingest/chunker.py` (`chunk_page`) | Heading-aware chunks of 400-800 tokens with ~10% overlap; a code block or table is never split; each chunk starts with its heading path (failure mode 3) |
| Embed | `ingest/pipeline.py` (`embed_with_cache`), `embeddings.py` (`VoyageEmbedder`) | Embeds only texts not yet in `embedding_cache` (keyed by a hash of the text), in batches, with a rate limiter and retries |
| Write | `db.py` (`replace_chunks`) | Replaces the chunks of one docs version in a single transaction, so a failed run leaves the old index whole |

The `chunks` table (`db.py`) holds the text, the page and heading path, the embedding with an
HNSW index (cosine) and a generated `tsvector` column with a GIN index for full-text search.
The result is 518 chunks from 83 pages.

## Online: answering a question

```
POST /ask {"question": ...}
  api/main.py          ask() -> Services.answer()
  generation/answer.py answer_question()                       trace "ask"
    retrieve           retrieval/variants.py retrieve_with_variant()   span "retrieve"
                         embeddings.py VoyageQueryEmbedder.embed_query()
                         retrieval/vector.py, fulltext.py, fusion.py, hybrid.py, rerank.py
    no chunks?         return "not found" without calling the model
    generate           generation/prompt.py build_user_prompt()       span "generation"
                         generation/llm_client.py LLMClient.complete()
    check              generation/citations.py parse_answer()
  api/models.py        to_response() -> AskResponse
```

**1. Request (`api/main.py`).** FastAPI validates the body with `AskRequest` (pydantic). A
middleware gives every request an id, which every log line carries and the response returns in
`X-Request-ID`. Everything expensive (the shared `httpx.AsyncClient`, the Postgres connection
pool, the clients for embeddings, reranker and LLM, the system prompt) is built once in
`lifespan` and reached through FastAPI dependencies, which tests replace with fakes.

**2. Retrieve (`retrieval/`).** `retrieve_with_variant` picks one of four variants by name, set
by `RETRIEVAL_VARIANT` (the deployed service uses `vector_rerank`):

- `vector` (`vector.py`): embeds the question and takes the 5 nearest chunks by cosine distance.
- `hybrid` (`hybrid.py`): the top 50 from vector search and the top 50 from Postgres full-text
  search (`fulltext.py`), merged with Reciprocal Rank Fusion (`fusion.py`, k = 60).
- `vector_rerank`, `hybrid_rerank` (`rerank.py`): the top 50 of vector or hybrid go to Voyage
  `rerank-3`, a cross-encoder that reads the question and each chunk together, and the best 5
  are kept.

The database connection goes back to the pool as soon as retrieval ends, before the slow model
call.

**3. Generate (`generation/`).** `build_user_prompt` numbers the chunks `[1]` to `[5]` and puts
them under the question; the system prompt is a versioned file (`prompts/answer_v1.txt`) that
says: answer only from the sources, cite them, and reply with one fixed sentence when they do
not contain the answer. `llm_client.py` sends it to Gemini Flash-Lite through OpenRouter and
records tokens, cost and latency. Every LLM call in the project, the eval judge included, goes
through this one client.

**4. Check (`generation/citations.py`).** `parse_answer` maps every `[n]` in the answer to its
chunk. A number outside the sources raises `InvalidCitationError`, which the API turns into a
502: a made-up citation never reaches the user. An answer that starts with the not-found
sentence and cites nothing counts as a refusal (`answered: false`).

**5. Response (`api/models.py`).** The answer text, `answered`, the cited sources (chunk id,
heading path, URL), retrieval time and the model's tokens, cost and latency.

### Errors

Errors from the services an answer depends on (`LLMError`, `EmbeddingError`, `RerankError`,
`psycopg.OperationalError`) become a 503 with a generic message; the details go only to the
log. `GET /health` runs `SELECT 1` and returns 503 when the database is unreachable.

## Observability

- **Logs** (`logging_setup.py`): one JSON line per event with `run_id` and `request_id`, e.g.
  `ask.done` with timings, tokens and cost. Cloud Run sends stdout to Cloud Logging. The
  question text is logged only when `LOG_QUESTIONS` is on.
- **Traces** (`telemetry.py`, `generation/answer.py`): one OpenTelemetry trace per question,
  `ask` with the child spans `retrieve` and `generation`, exported to Langfuse. FastAPI's own
  instrumentation is off, so health checks do not create traces.
- **Runs** (`run_context.py`): every command (ingest, evals) writes `runs/*.jsonl` with its git
  commit and an allowlisted settings snapshot, so a report can be traced back to the code and
  config that produced it.

## Evals and the gate

The evals call the same code as the API, `retrieve_with_variant` and `answer_question`, so
they measure what users get.

| Module | What it measures |
|---|---|
| `evals/run_evals.py` | Retrieval on a golden set: recall@5 and MRR per question |
| `evals/run_answer_evals.py`, `evals/judge.py` | Answers: faithfulness and correctness from an LLM judge (Qwen, rubric in `evals/rubrics/`), refusal checked in code |
| `evals/calibrate.py`, `evals/agreement.py` | Whether the judge agrees with human labels: Cohen's kappa with a bootstrap interval |
| `evals/check_thresholds.py` | The gate: fails CI when a metric drops below `evals/thresholds.yaml`, and lists questions that got worse than on `main` |
| `evals/latency_probe.py` | Latency and cost of the deployed service, from the outside |

Reports are committed in `evals/reports/`, one per variant and golden set, with every question's
result, so a pull request shows exactly which questions changed.

## Deployment

`.github/workflows/deploy.yml` builds the `Dockerfile` image on every push to `main`, pushes it
to Artifact Registry and deploys it to Cloud Run (`europe-west3`, at most one instance, scale to
zero). GitHub authenticates through Workload Identity Federation, so no service account key
exists. Secrets (database URL, API keys) come from Secret Manager. The database is Neon
Postgres with pgvector; the service connects with a read-only role. Details in
[deploy.md](deploy.md).
