# Decisions

Short records of why something was chosen. Every new dependency gets an entry here
(what, why, alternatives).

## Dev tooling (DC-2)

**What:** ruff (lint and format), mypy in strict mode (types), pytest (tests),
respx (mock HTTP calls made with httpx), pre-commit (run the checks before each commit).
All are dev-only dependencies in the `dev` dependency group, so they are not installed
in the production image.

**Why:**
- ruff replaces several tools with one fast tool and one config section in `pyproject.toml`.
- mypy strict makes missing or wrong type hints a failing check, not a review comment.
- pytest markers (`llm`, `integration`) keep paid API calls and database tests out of the
  default `uv run pytest`, so the default run is fast, free and offline.
- respx lets unit tests fake the responses of the shared `httpx.AsyncClient`, so no test
  needs the network.
- pre-commit runs the same checks as CI locally, so a broken commit is caught before the push.

**Alternatives considered:**
- flake8 + black + isort: three tools and three configs for what ruff does alone.
- pyright instead of mypy: fine tool, but the project rules already name mypy strict.
- unittest instead of pytest: more boilerplate, no markers, weaker fixtures.
- responses or pytest-httpx instead of respx: respx is built for httpx, which is our HTTP client.
- Plain git hooks or lefthook instead of pre-commit: pre-commit is the common standard
  and its config is a single readable YAML file.

## Database driver and settings (DC-3)

**What:** `psycopg[binary]` (PostgreSQL driver, version 3), `pydantic-settings`
(typed settings read from environment variables and `.env`) and `pydantic` (validation).
All three are runtime dependencies. `pydantic` is also pulled in by `pydantic-settings`, but
`config.py` imports it directly, so it is declared directly too instead of relying on a
transitive dependency.

**Why:**
- psycopg 3 is the driver named in the stack. One library covers both the plain blocking API
  (used by the ingestion CLI, which is a batch job) and the async API (used later by the FastAPI app).
- The `binary` extra ships a prebuilt client library, so installing needs no C compiler and
  no system `libpq`. That keeps `uv sync` working the same on a laptop, in CI and in the container.
- pydantic-settings turns environment variables into a typed object that is validated once at
  startup. A missing or malformed variable fails immediately with a clear message, not deep
  inside a query. It also reads `.env` locally, so no secret lives in code.

**Alternatives considered:**
- psycopg2: older generation, no built-in async support.
- asyncpg: fast, but async only and with its own API, so the ingestion CLI would need an event loop.
- SQLAlchemy: a large ORM layer. The schema is one table and the queries (vector search, full-text,
  RRF) are easier to read and explain as plain SQL.
- `os.environ` plus `python-dotenv` by hand: no validation or types, every module would parse
  strings on its own.

## Corpus source: published HTML from docs.spring.io (DC-3)

**What:** the corpus is the rendered reference documentation from
`https://docs.spring.io/spring-boot/3.5/reference/` (83 pages listed in the site's sitemap),
downloaded with `httpx` and parsed with `beautifulsoup4` using Python's built-in `html.parser`.
`httpx` is a runtime dependency here (it was only a dev dependency through respx before) and is
also the HTTP client the rest of the stack uses.

**Why:**
- The source files in the Spring Boot repository are AsciiDoc built with Antora. Antora-specific
  macros (`javadoc:`, module `xref:`s, attributes from `antora.yml`) are only resolved by the full
  Antora build. The published HTML is the output of that build, so the text is already clean.
- In HTML, code blocks (`<pre>`), tables (`<table>`) and headings (`<h2>`...) are separate
  elements, which makes "never split code blocks or tables" straightforward.
- Every chunk can keep the URL of its page, so citations can link to the official docs.
- Writing an AsciiDoc parser adds no value for this project's goal (measured RAG quality).

**Pinning trade-off:** docs.spring.io only serves the minor line (`/3.5/`); `/3.5.16/` redirects to
it. The download script therefore checks the version on every page (the "Edit this page" link
points to the `v3.5.16` git tag) and refuses to continue on any other version. It also writes a
manifest with URL, download time and SHA-256 per page, and ingestion verifies those checksums.

**Alternatives considered:**
- Own AsciiDoc parser over the git sources: exact tag pinning, but a lot of parsing code with no
  AI engineering value, and Antora macros would still need handling.
- Asciidoctor (Ruby or Node): adds a non-Python runtime to development, CI and the image, does not
  resolve Antora macros on its own, and its HTML output would still need parsing.
- `selectolax` or `lxml` instead of BeautifulSoup: faster, but speed does not matter for 83 pages,
  and BeautifulSoup is the most widely known API.

## Small chunks: keep h2 boundaries, decide with evals (DC-3)

**Problem:** on the full corpus, 245 of 561 chunks (44%) are below the 400-token minimum
(57 below 100). 182 of them are small because the next h2 section starts a new chunk, 56 are
the last chunk of a page. Example, 74 tokens:
`features/external-config.html`, "Working With YAML > Directly Loading YAML" (two short
paragraphs about `YamlPropertiesFactoryBean` and `YamlMapFactoryBean`).

**Update (DC-4), counted with the real voyage-4-lite tokenizer:** the 4-characters-per-token
estimate overcounted (example sentence: 13 estimated, 9 real tokens). With real counts the corpus
is 192,162 tokens in 510 chunks, median 370 tokens, and 271 chunks (53%) are below 400 (76 below
100). 6 are above 800 (large tables). No code block or table is split. The same text is now
fewer tokens, so more sections fall under the minimum. This makes the eval comparison below
more important, not less.

**Decision:** keep the rule "a new h2 always starts a new chunk" for now.

**Why:**
- There is no retrieval metric yet. Merging short h2 sections would mix two topics in one chunk,
  which may also hurt retrieval, and that cannot be judged without numbers.
- Once the golden dataset exists, both variants are compared on recall@5. That is a cheap
  experiment: re-ingestion takes seconds.
- Small chunks are not broken chunks: no code block or table is split (checked on all pages).

**Alternative:** merge consecutive short h2 sections until the chunk reaches min_tokens.
Fewer small chunks, but chunks that cover two topics.

## Embeddings: Voyage AI voyage-4-lite over the REST API (DC-4)

**What:** chunks are embedded with Voyage AI `voyage-4-lite` (1024 dimensions, 32,000-token
context, `input_type="document"` for chunks and `"query"` for questions). Calls go straight to
`POST https://api.voyageai.com/v1/embeddings` with the shared `httpx` client. Tokens are counted
with the model's own tokenizer (`tokenizer.json` from Hugging Face `MongoDB/voyage-4-lite`) through
the `tokenizers` library.

**Why an API and not a local model:** this is how most production RAG systems work, and it brings
the operational questions that matter (cost per query, batching, rate limits, retries, caching,
re-embedding after a model change). It also keeps the Cloud Run image small: no model weights,
no CPU inference.

**Why Voyage and not OpenAI `text-embedding-3-small`:** both cost $0.02 per 1M tokens and both
fit the largest chunk (about 1,200 tokens). Voyage gives 200M free tokens per account and bills
monthly for usage, while OpenAI needs a $5 prepayment. The whole corpus is about 250K tokens, so
the free tier covers the project. Voyage is also the provider the Anthropic docs point to, and its
`input_type` (separate query and document embeddings) is built for retrieval.

**Why plain httpx and not the `voyageai` SDK:** the SDK pulls in requests, aiohttp, numpy, pillow
and langchain-text-splitters and does not use httpx, so respx could not mock it in tests. The
REST call is one request; retries with exponential backoff on 429 and 5xx are written and tested
here.

**Settings that matter:**
- `truncation=false`: the API truncates over-long inputs silently by default. An error is better
  than an embedding of half a chunk.
- The tokenizer file is downloaded with the corpus and pinned by its SHA-256, so ingestion works
  offline and always counts tokens the same way.

**Cost of the `tokenizers` dependency:** it also installs `huggingface-hub` and a few helpers
(fsspec, tqdm, hf-xet). Only `Tokenizer.from_file` is used, with no calls to Hugging Face.

**Alternatives considered:**
- OpenAI `text-embedding-3-small`: the most widely known model, same price, but prepaid credits.
- A local model (for example `bge-m3`): free and private, but a much larger image and CPU
  inference on Cloud Run. Small local models (512-token limit) would truncate our chunks.
- Approximate token counts (4 characters per token): no dependency, but chunk sizes would not
  match what the model sees.

## Answer model: Gemini free tier now, behind a provider-neutral client (DC-5)

**What:** answers are generated by a Gemini Flash-Lite model on the Gemini API free tier, called
over plain httpx. All generation code depends only on a small `LLMClient` protocol in
`generation/llm_client.py`; `LLM_PROVIDER` in the settings picks the implementation.

**Why:**
- The free tier costs nothing while the pipeline is being built.
- Switching to Claude means adding an `AnthropicClient` (official `anthropic` SDK) and changing
  `LLM_PROVIDER`. The prompt, the citation parser, retrieval and the API do not change, because
  sources are numbered `[1]`..`[n]` in the prompt instead of using one provider's native
  citation feature.
- Estimated cost with Claude Haiku 5.5 ($0.10 / $0.50 per 1M tokens), for comparison: about
  $0.0005 per question (about 3,000 input and 300 output tokens), about $2-3 for all answers in
  this project. Cost and latency are logged per call, so the real numbers replace this estimate.

**Trade-offs of the free tier:**
- Prompts may be used to improve Google's products. Acceptable here: the context is public
  Spring Boot documentation and the questions are about it.
- On Gemini 3.6 Flash and newer, `temperature` is ignored, so answers are not fully
  deterministic. This matters most for the LLM judge (planned temperature 0) and is revisited
  there.
- Free-tier rate limits are per project and shown in Google AI Studio, not in the public docs.
  For this project (AI Studio, 2026-11-29): Gemini 3.5 Flash Lite 15 requests/min, 250K
  tokens/min, 500 requests/day; Gemini 3.8 Flash only 5/min and 20/day. Flash-Lite is the only
  one that fits evals: one run (50 answers plus about 100 judge calls) uses about 150 requests,
  so about 3 full runs per day.

**Alternatives considered:**
- Claude Haiku 5.5 / Sonnet 5.5 right away: fits the rest of the portfolio (the planned
  llm-gateway speaks the Anthropic API) but needs prepaid credits. Kept as the next step.
- Claude's native citations: exact cited spans, but tied to one provider. Possible later
  improvement once Claude is the provider.
- The `google-genai` SDK: one more dependency for a single REST call; plain httpx matches the
  Voyage client and is mocked with respx in tests.

## HTTP API: FastAPI, uvicorn and psycopg-pool (DC-6)

**What:** `POST /ask` and `GET /health` served by FastAPI on uvicorn. Database connections come
from an async `psycopg_pool.AsyncConnectionPool`; one shared `httpx.AsyncClient` carries the
Voyage and LLM calls. Both are created once at startup (FastAPI `lifespan`) and closed at
shutdown.

**Why:**
- FastAPI is the stack named in CLAUDE.md: async endpoints, pydantic v2 models for the request
  and response, generated OpenAPI docs, and dependency overrides that let tests replace the
  pipeline with fakes.
- uvicorn is the usual ASGI server for FastAPI and runs as a single process in the Cloud Run
  container.
- A pool instead of one connection per request: opening a Postgres connection costs a network
  round trip and authentication. The pool keeps a few open, checks a connection before handing
  it out (Cloud Run may drop idle connections) and gives it back right after retrieval, so it
  is not held during the slow LLM call.

**Alternatives considered:**
- Blocking retrieval in a thread pool (`run_in_threadpool`): smaller change, but two HTTP
  clients and a thread per waiting request.
- A new connection per request without a pool: no dependency, but slower and no limit on the
  number of connections.
- Flask or Django: synchronous by default, or more framework than one endpoint needs.

## Hybrid retrieval: OR full-text query, ts_rank, RRF with k=60 (DC-10)

**What:** the `hybrid` variant (`RETRIEVAL_VARIANT=hybrid`) runs vector search and Postgres
full-text search, takes 50 candidates from each, merges them with Reciprocal Rank Fusion
(k=60) and keeps the top k. Plain SQL on the existing `content_tsv` column and GIN index, no new
dependency.

**Why:**
- Full-text matches exact words, which vector search can blur: property names such as
  `spring.data.redis.host` stay one lexeme in the `english` configuration.
- OR instead of AND: `plainto_tsquery` and `websearch_to_tsquery` join the question's words with
  AND, and a chunk rarely contains every word of a long natural question. The query takes the
  lexemes of `plainto_tsquery` and joins them with `|`.
- `ts_rank` without length normalization ranked best in a free full-text-only run over both
  golden sets (no embeddings needed):

  | rank function | v1 recall@5 | v1 MRR | v2 recall@5 | v2 MRR |
  |---|---|---|---|---|
  | `ts_rank` | 0.844 | 0.649 | 0.789 | 0.596 |
  | `ts_rank`, normalization 1 | 0.756 | 0.633 | 0.807 | 0.576 |
  | `ts_rank_cd` | 0.667 | 0.331 | 0.632 | 0.317 |
  | `ts_rank_cd`, normalization 1 | 0.689 | 0.350 | 0.649 | 0.338 |

  `ts_rank_cd` scores how close the matched words are to each other, which says little when
  the query is a long OR list.
- RRF uses only positions, so cosine similarity and `ts_rank` need no common scale. k=60 is
  the value from the original paper (Cormack, Clarke and Buettcher, 2009); it is not tuned on
  the golden set, which has too few questions to tune it without overfitting.
- 50 candidates per search let a chunk ranked low by one search and high by the other reach
  the top k. Both queries are indexed and the corpus has a few hundred chunks, so it is cheap.

**Alternatives considered:**
- Weighted sum of normalized scores: needs a weight and a normalization, both tuned on the
  golden set.
- `websearch_to_tsquery` (used by `evals/find_sources.py` for short keyword searches): AND
  semantics, empty results for most golden questions.
- A search engine (Elasticsearch, OpenSearch) or BM25 extension: better ranking than
  `ts_rank`, but another service or extension to run, for a corpus of a few hundred chunks.

**Result:** this first version ranks worse than vector alone (v2 MRR 0.753 against 0.786,
v1 0.849 against 0.938), because the OR query matches almost every chunk and plain RRF gives
the weak full-text list the same weight as vector search. Details in docs/failure-modes.md #5.
The default variant stays `vector`.

## Candidate pool for the reranker: vector, not hybrid (DC-11)

**What:** the retrieval evals now take 50 chunks and report recall@20 and recall@50 next to
recall@5 and MRR@10 (MRR still counts only the top 10, so it compares with earlier reports).
They were run on golden v2 only: v1 is at the ceiling for vector (recall@5 1.000), so it could
show regressions but never a gain, and from now on decisions are made on v2.

**Result on golden v2 (57 answerable questions):**

| variant | recall@5 | MRR@10 | recall@10 | recall@20 | recall@50 | worst rank |
|---|---|---|---|---|---|---|
| vector | 0.947 | 0.786 | 0.982 | 1.000 | 1.000 | 19 (G24) |
| hybrid | 0.895 | 0.753 | 0.947 | 0.965 | 1.000 | 29 (G42) |

Ranks within the top 10 are the same as in the DC-10 reports for every question, which checks
that the longer retrieval did not change them.

**Why it matters:** a reranker can only reorder what it is given. Vector search already has
the expected source of every v2 question in its top 20, so a reranker over 20 vector
candidates could reach all of them, while hybrid needs 50 candidates for the same coverage.
Hybrid moves some vector misses up (G24 19 -> 10, G49 8 -> 4, G66 5 -> 1) and others far down
(G42 1 -> 29, G04 2 -> 27), so as built in DC-10 it adds nothing measurable to the pool.

**Limits:** the difference is not significant. On recall@5 only 5 questions differ (hybrid
wins 1, vector 4; exact sign test p = 0.38), and on MRR 13 questions are better and 13 worse.
The fair reading is "hybrid adds nothing measurable", not "hybrid is worse". recall@20 of
1.000 is a ceiling too: the corpus has 518 chunks, so the top 20 is about 4% of it, and v2
cannot tell two pools apart beyond that point. The reranker will therefore take 50 vector
candidates, which leaves margin for harder questions at little extra cost. The result is for
this corpus and these questions; it does not say full-text never helps.

**Alternatives considered:**
- Tune hybrid (weighted RRF, fewer full-text candidates, a stricter query) before the
  reranker: possible, but the pool it should improve is already complete with vector.
- Keep both golden sets as tune and check sets: v1 at the ceiling cannot show that a change
  helps, so it is a weak tuning set.

## Reranker: Voyage rerank-3 over the REST API, on vector and hybrid pools (DC-12)

**What:** two new retrieval variants. `vector_rerank` reorders the vector top 50 and
`hybrid_rerank` (the variant SCOPE.md names) reorders the hybrid top 50, both with Voyage AI
`rerank-3` (`POST https://api.voyageai.com/v1/rerank`), and keep the best k. The reranker gets
the chunk text exactly as it was embedded, which already starts with its heading lines.

**Why both pools:** DC-11 found that vector search alone has every v2 source in its top 20, so
the vector pool is the one the data points to. SCOPE.md fixes `hybrid_rerank` and its README
table, and changes to SCOPE wait until the project is finished. Both variants share one code
path; only the pool differs. One eval run compares them, and the default variant is chosen from
that result, not in advance.

**Why an API and not a local cross-encoder:** the same reasons as the embeddings (DC-4): no
model weights in the Cloud Run image and no CPU inference. A local cross-encoder such as
`bge-reranker-v2-m3` needs torch and would take seconds per question for 50 chunks of up to
800 tokens on CPU. Voyage is already the embedding provider, so the key, the httpx client and
the retry rules are shared and no dependency is added.

**Why rerank-3 and not rerank-3-lite:** quality is what is measured here, and both are free in
practice. Billed tokens are question tokens x documents + all document tokens, about 30K per
question with 50 chunks, so about 1.7M for one run over golden v2. Voyage gives 200M free
tokens per account for both models; after that rerank-3 costs $0.05 per 1M tokens (about
$0.0015 per question) and rerank-3-lite $0.02. The Voyage docs disagreed on the current model
when this was written: the reranker guide lists rerank-3 as current, the API reference still
names rerank-2.5. The model is a setting (`RERANKER_MODEL`).

**Settings that matter:**
- `truncation=false`, as for the embeddings: an error is better than a score for half a chunk.
- `top_k`: the API returns only the best k, never more than the candidates sent.
- The answer is checked: an index outside the list or a chunk returned twice is an error,
  because it would put the wrong chunk into the context. Equal scores keep the pool order.

**Criterion, fixed before the eval run:** a rerank variant can become the default only if no
golden v2 question drops from rank 1 compared with `vector`, and recall@5 and MRR@10 are not
lower. Every question that gets worse is listed and explained. Nothing is tuned on v2.

**Result on golden v2 (57 questions, 50 candidates, rerank-3):**

| Variant | recall@5 | MRR@10 | rank 1 | recall@50 |
|---|---|---|---|---|
| vector | 0.947 | 0.786 | 38 | 1.000 |
| hybrid | 0.895 | 0.753 | 38 | 1.000 |
| vector_rerank | 1.000 | 0.909 | 48 | 1.000 |
| hybrid_rerank | 1.000 | 0.909 | 48 | 1.000 |

- Against vector, the reranker moves 16 questions up and 4 down (sign test p=0.012). The MRR@10
  difference is +0.124, paired bootstrap 95% percentile CI [+0.042, +0.208] (10,000 resamples,
  seed 0). Every source is now in the top 5; vector missed G24 (rank 19) and G41 (rank 9).
- `vector_rerank` and `hybrid_rerank` give the same rank on every question: both pools hold all
  expected sources and the reranker scores each chunk on its own, so the pool order does not
  matter here. Their top 5 lists are identical for 48 of 57 questions.
- **The criterion fixed before the run is not met.** Three questions drop from rank 1: G22
  (1 -> 2, "Importing Container Configuration Interfaces" ranked above "Using Testcontainers at
  Development Time"), G32 (1 -> 2, the intro of the same testing page ranked above "Testing With
  a Running Server") and C11 (1 -> 3, "Docker Compose Support > SSL support" ranked above
  "Connecting to Redis"). G04 drops from 2 to 4. All four sources stay in the top 5, so the
  model still gets them as context.

**Decision:** the default stays `vector`, as the criterion says. `vector_rerank` is the
candidate for the answer evals: it has every source in the top 5 and is simpler than
`hybrid_rerank` (no full-text query) with the same ranks. The answer evals (faithfulness and
correctness) decide whether the three rank-1 drops cost anything in the answers.

**Alternatives considered:**
- Rename `hybrid_rerank` to `vector_rerank` in SCOPE.md: matches the DC-11 result, but changes
  the contract mid-project.
- Cohere Rerank: comparable quality, but another provider, key and client.
- A local cross-encoder: free per call, but a much larger image and slow CPU inference.
- An LLM as reranker (score each chunk with a prompt): flexible, but 50 LLM calls or one long
  call per question, slower and more expensive than a model trained for the task.

## LLM judge: Claude Haiku 5.5 through the official anthropic SDK (DC-13)

**What:** the answer evals will be graded by Claude Haiku 5.5 (`claude-haiku-5-5`), called
through `AnthropicClient` in `generation/llm_client.py`, behind the same `LLMClient` protocol as
Gemini. Answers are still generated by Gemini Flash-Lite. The judge has its own settings
(`JUDGE_PROVIDER`, `JUDGE_MODEL`, `JUDGE_EFFORT`, prices) and is opened with
`open_judge_client`, a context manager that closes the provider's HTTP client.

**Why a different model family from the answer model:** a judge from the same model grades
its own answers, a known bias in LLM-as-judge setups. Calibration against labels written by
hand (Cohen's kappa, SCOPE.md) measures how well the judge agrees with a person either way.

**Why Haiku and not Sonnet:** an estimate for the whole project (all variants, a consistency
check, calibration rounds, CI runs and reruns) is about 2,500-3,200 judge calls of about
1,000-3,900 input tokens each. At list prices that is about $22-40 with Sonnet 5.5
($2 / $10 per 1M tokens) and about $1-3 with Haiku 5.5 ($0.10 / $0.50 for prompts up to
100K tokens). Gemini Flash-Lite would be free, but it would grade itself, and its free tier
(500 requests per day, shared with the answers) allows about two variants a day. If the kappa
is too low, the judge model is one setting away.

**No temperature 0:** Claude Haiku 5.5 rejects sampling parameters (a 400), and Gemini 3.6+
ignores temperature, so the judge cannot be made deterministic. Its consistency will be
measured instead: the same answers judged twice, with the share of equal verdicts reported.
Thinking is on by default; `JUDGE_EFFORT=low` keeps it short and cheap, and thinking tokens
count toward `max_tokens` (so the judge gets 2,048 output tokens).

**Why the SDK and not plain httpx:** the project rules name the official SDK for Claude, and it
brings typed responses, retries (408, 409, 429, 5xx, network errors; set to 5) and API version
handling. The cost: `anthropic` 2.x is built on `httpx2`, a fork of httpx, so the SDK cannot
share the app's `httpx.AsyncClient` and respx cannot mock it. Tests give the SDK an
`httpx2.MockTransport` instead, which also sends nothing over the network. `httpx2` was already
installed through `huggingface-hub`; the SDK adds `jiter`, `sniffio` and `docstring-parser`.

**Alternatives considered:**
- Plain httpx against `/v1/messages`, like the Gemini and Voyage clients: one HTTP stack and
  respx, but retries, error types and API versions would be written and kept up by hand.
- Claude Sonnet 5.5 as the judge: stronger, about 20 times the cost.
- Gemini Flash-Lite as the judge: free, but grades its own answers and shares a small daily
  quota with the answers.

## Answer evals: binary verdicts from a rubric in YAML, refusal checked in code (DC-14)

**What:** `evals/run_answer_evals.py` runs the whole service on every golden case and grades
the answers. The judge (`evals/judge.py`) gives one pass or fail per metric:
- faithfulness: every claim of an answer is in the sources the answer model was given,
- correctness: the answer states the key facts of the golden case's reference answer.
Refusal (saying "not found" to a question the docs do not answer) is checked in code from
`ParsedAnswer.answered`, with no judge call. The rubric is `evals/rubrics/answer_v1.yaml`; its
pass and fail criteria fill a `{criteria}` slot in `prompts/judge_faithfulness_v1.txt` and
`prompts/judge_correctness_v1.txt`. Rubrics are versioned like prompts: never edited once used.

**Why binary verdicts and not a 1-5 scale:** a pass or fail is easier to define in a rubric,
easier for a person to label in the calibration (DC-15), and Cohen's kappa on two classes is
easy to read. A 1-5 scale invites the judge to pile up at 4, and a difference of one point means
little.

**Why reasoning before the verdict:** the reply is `{"reasoning": ..., "verdict": ...}`, so the
model goes through the claims before it decides, and a person can check each failure from the
report. A reply that is not this JSON is a judge error: it stays in the report, is counted, and
is left out of the average, so it cannot pass as a fail or a pass.

**Why faithfulness sees the sources, but correctness does not:** faithfulness asks whether the
answer model stayed inside its context, so it needs the context. Correctness asks whether the
user got the right facts, so it compares with the reference answer only. Each report row also
records whether an expected source was among the chunks given to the model, which tells a wrong
answer caused by retrieval apart from one caused by the answer model.

**Dependency:** `pyyaml` reads the rubric (and later `evals/thresholds.yaml`); it was already
installed through `huggingface-hub` and `pre-commit`, now it is a direct dependency, read with
`yaml.safe_load`, which builds only plain data. `types-pyyaml` gives mypy its types.

**Alternatives considered:**
- One judge call that grades both metrics: half the calls, but the two criteria leak into each
  other (an incomplete answer marked unfaithful), and one reply breaks two scores.
- An eval library such as RAGAS or DeepEval: ready metrics, but its prompts and scores are
  harder to version, read and explain, and it adds many dependencies.
- The rubric inside the prompt file: one file less, but the criteria would not be data that a
  report can name by version and checksum.

**Judge v1 was too strict, so v2 judges core facts only:** the first run graded correctness
with `answer_v1` (prompt `judge_correctness_v1`), which made every fact of the reference answer
required. A second opinion (another model) went through all 32 judged correctness fails of the
vector run: 21 gave the fix but missed an alternative, a caveat or background, 4 had an
over-long reference, 3 were borderline and only 3 (G24, G64, C13) really missed the fix. The
judge often called the omission minor and failed the answer anyway. `answer_v2` uses
`judge_correctness_v2`, which splits the reference into core facts (the fix, the cause when the
question asks why, the core of every part the question asks) and supporting facts, and fails
only a missing or wrong core fact. It returns the missing facts of both kinds, kept in the report
but not scored, and has two invented few-shot examples (no golden cases, to avoid leakage).
Faithfulness keeps its v1 prompt: of about 98 verdicts only C01 and C08 looked too strict, and
G10, G40 and G67 were real fails (the answer repeats a premise of the question that the
sources do not state). It waits for calibration.

Results on golden v2 (answers by Gemini Flash-Lite, answer_v1 prompt; judge Claude Haiku 5.5,
effort low; each run generates the answers again):

| Variant | Rubric | faithfulness | correctness | on answered | "not found" on answerable | refusal |
|---|---|---|---|---|---|---|
| vector | answer_v1 | 0.917 (48) | 0.281 (57) | 0.333 (48) | 9 | 1.000 (11) |
| vector_rerank | answer_v1 | 0.960 (50) | 0.351 (57) | 0.400 (50) | 7 | 1.000 (11) |
| vector | answer_v2 | 0.894 (47) | 0.684 (57) | 0.812 (48) | 9 | 1.000 (11) |
| vector_rerank | answer_v2 | 0.920 (50) | 0.754 (57) | 0.843 (51) | 6 | 1.000 (11) |

With v2, G64 and C13 still fail in both runs, and G24 fails in vector (the answer never names
`management.endpoints.web.exposure.include`) but passes in vector_rerank, whose answer names it.
G15, G38, C06 and G52 pass in vector. This is a smoke test, not a calibration: the prompt was not
tuned on these questions, and the agreement with human labels is measured in DC-15. Questionable
v2 fails remain, e.g. G02 (the answer extracts to a directory with another name). Each run had
one judge error: a faithfulness reply with invalid JSON (an unescaped quote in the reasoning),
counted and left out. If that grows, the Anthropic structured output option can force valid
JSON.

The answers vary between runs (Gemini gets no temperature), so a few questions flip without any
change, e.g. G38 between the two vector_rerank runs. vector_rerank against vector with judge v2:
10 scores better, 5 worse. That is noise-sized; the decision about the default variant waits for
the paired comparison with `evals/bootstrap.py` and repeated runs.

The "not found" answers to answerable questions (9 of 57 in vector, mostly with the source in
the context) are a prompt problem of `answer_v1`, not of the judge: questions that name a tool
the docs do not mention, and questions with several parts of which only one is in the context.
They are left for a separate task (an `answer_v2` prompt), measured with the judge fixed.

## LLM calls through OpenRouter, with a pinned provider per model (DC-15)

**What:** the answers (Gemini Flash-Lite) and the eval judge (Claude Haiku 5.5) are called
through OpenRouter's chat completions API by `OpenRouterClient` in `generation/llm_client.py`,
over plain httpx, behind the same `LLMClient` protocol. It is the default for both
(`LLM_PROVIDER` and `JUDGE_PROVIDER` = `openrouter`). The direct `GeminiClient` and
`AnthropicClient` stay as a fallback. Voyage embeddings and the reranker stay direct: OpenRouter
does not offer them, and changing the embedding model would mean a new ingest.

**Why:** one key, one bill and one usage page instead of a console per LLM vendor, and any
model is one setting away. That matters for the next tasks: comparing judge models during
calibration and choosing the answer model by evals. It also drops a client: one HTTP stack
(httpx, mocked with respx) instead of httpx plus the SDK's httpx2.

**Pinned provider:** OpenRouter can run one model at several companies (Haiku 5.5: Anthropic,
Vertex, Bedrock, Azure, AWS) and falls back between them by default. The client sends
`provider: {only: [<slug>], allow_fallbacks: false, require_parameters: true}`, so a request
runs at the chosen provider, with every parameter it sent, or fails. Defaults: `anthropic` for
the judge, `google-ai-studio` for the answers (not its cheaper `flex` tier). The provider that
answered is logged with every call and stored in the eval reports. An empty
`*_ROUTING_PROVIDER` lets OpenRouter choose, for models with one provider only.

**Settings mapping:** `reasoning.effort` replaces the vendor settings: `minimal` for the answers
(was Gemini `thinkingLevel=MINIMAL`), `low` for the judge (was Anthropic `effort=low`).
`exclude: true` keeps the reasoning text out of the response. No temperature, as before.

**Cost:** OpenRouter passes the providers' token prices through and returns the billed cost in
`usage.cost` with every response, which the client logs instead of computing it from a price
table. It charges 5.5% (at least $0.80) on buying credits. Gemini answers are no longer on
Google's free tier: about $0.07 per answer eval run on golden v2.

**Errors:** OpenRouter can return an error with HTTP 200, as a top-level `error` or on the
choice; both raise `LLMError`. 429 and 5xx are retried with the shared `post_with_retries`
(also used by `GeminiClient`); 402 (no credits) is not.

**Alternatives considered:**
- Keep the direct APIs: no fee and the Gemini free tier, but two consoles, two keys and two
  client stacks, and every new model family needs a new client.
- Our own llm-gateway now: planned as a separate project. Its value is control (budgets,
  cache, tracing, fallback rules), not adapters to every vendor; it will use OpenRouter as an
  upstream.
- LiteLLM as a library: one interface in code, but still a key and an account per vendor.

**Check: the same models through OpenRouter give the same results.** Answer evals, vector,
golden v2, rubric `answer_v2`, against the DC-14 report (direct Gemini and Anthropic APIs):

| Run | faithfulness | correctness | on answered | "not found" on answerable | refusal | judge errors | cost (answers + judge) |
|---|---|---|---|---|---|---|---|
| DC-14, direct APIs | 0.894 (47) | 0.684 (57) | 0.812 (48) | 9 | 1.000 (11) | 1 | $0.0719 + $0.0429 |
| DC-15, OpenRouter | 0.957 (47) | 0.702 (57) | 0.833 (48) | 9 | 1.000 (11) | 1 | $0.0718 + $0.0423 |

All 68 answers ran at Google AI Studio and all 96 judge calls at Anthropic, as pinned. Against
DC-14, 5 scores went up and 1 down (G37 correctness), fewer changes than between two runs on the
direct APIs in DC-14, so the switch moved nothing beyond run-to-run noise. The cost is the
same, so OpenRouter adds no token markup. With `reasoning.effort=low` the judge used about 65
thinking tokens per call, so low effort reaches Haiku 5.5 as low effort. A live test
(`pytest -m llm tests/test_llm_live.py`) checks both models and their providers.

**Next: the judge and the answer model are chosen by measurement, not from a leaderboard.**
OpenRouter makes a model one setting away, so cheaper or free models are tempting, but a
"better" model for this project is the one that scores better on our own evals:
- Judge (DC-16, calibration): the user labels 50-60 answers pass or fail against the
  `answer_v2` rubric. Then 3-4 judge candidates grade the same answers, for example Claude
  Haiku 5.5, Qwen4 35B A3B and one stronger model, and each gets Cohen's kappa against the
  labels. The cheapest judge with a high enough kappa wins. The judge must not be from the
  answer model's family (Gemini), so it does not grade its own answers. Haiku stays the judge
  until then: it costs about $0.04 per eval run, so a cheaper judge saves only cents.
- Answer model (a task after DC-16): 3-4 candidates, for example Gemini Flash-Lite, a free
  model and a cheap paid one, each run through `run_answer_evals` on golden v2 with the same
  retrieval and the calibrated judge. Chosen on correctness, faithfulness, refusal, cost and
  latency. A new answer model is a new baseline for every answer eval.
- Free models (`:free`) are limited to 20 requests a minute and 50 a day, or 1000 a day after
  $10 of credits bought once. One answer eval run needs about 68 answer calls and about 105
  judge calls, so free models only fit after that purchase, and their list changes often.

## Structured logging: JSON events, one wide event per question, a JSONL file per run (DC-16)

**What:** `logging_setup.py` sets up stdlib `logging` once per process. Code logs events with
fields (`log_event(logger, "llm.call", model=..., cost_usd=...)`), and a JSON formatter writes
each as one line with `timestamp`, `severity`, `message`, `event`, `run_id`, `request_id` and
the fields. The API writes JSON lines to stdout (Cloud Run passes them to Cloud Logging, which
reads `severity`, `message` and `timestamp`), uvicorn's lines included. Commands write short text
to stderr, so their stdout stays their result, and evals and ingest also write every line as
JSON to `runs/<UTC time>_<command>_<run id>.jsonl` (gitignored) through `run_context.logged_run`.

**Events:**
- `run.start` / `run.end` (commands) and `service.start` (API): schema version, git commit and
  dirty flag, argv, and an allowlist of settings with the answer prompt and corpus manifest
  checksums. An allowlist, not "all settings minus secrets": `DATABASE_URL` is a plain string
  that contains the database password.
- `llm.call`, `embedding.call`, `rerank.call`: one per external call, with model, provider,
  tokens, `cost_usd`, `latency_ms`.
- `llm.retry`, `embedding.retry`, `rerank.retry` (WARNING): attempt, problem, wait. Rate limits
  were invisible before.
- `ask.done`: one wide event per question, the line to analyse: chunk ids and scores, cited
  chunk ids, `retrieval_ms`, `llm_ms`, `total_ms`, tokens and cost. p50/p95 latency for the
  README can be computed from it before tracing exists.
- `eval.case`, `eval.done`: scores per case and per run. Answer texts and judge reasons stay in
  the eval reports, which now store the `run_id` of their log file.

**Ids from context, not parameters:** `run_id` and `request_id` live in `contextvars`. A logging
filter on our handlers copies them to every record, also from other libraries. Each asyncio task
gets its own copy, so concurrent requests do not mix. The API sets `request_id` in an HTTP
middleware and returns it in `X-Request-ID`; the evals use the case id. It is called
`request_id`, not `trace_id`: a trace id will come from OpenTelemetry.

**Privacy:** the public `/ask` has no accounts, and users may paste stack traces. `ask.done` logs
the question's length and a 12-character sha256 prefix; the text only with `LOG_QUESTIONS=true`.

**Left for the tracing task:** prompts and chunk texts, the timing tree of one request, and the
OpenTelemetry GenAI attribute names (`gen_ai.*`), which are still changing. Spans will go at the
same call sites as these events; no shared wrapper is built before OpenTelemetry is in.

**Alternatives considered:**
- structlog: nicer API and processors, but a new dependency and a second model of logging, for
  about 30 lines of formatter.
- python-json-logger: a formatter only; the same small gain.
- Logging every step as its own event (retrieval, answer, verdict): more lines, the same data as
  one wide event per question, and harder to sum up.

**Check (answer evals, vector, golden v2, through OpenRouter):** the run wrote one 196 KB file
of 369 lines: run.start, 68 embedding.call, 162 llm.call, 68 ask.done, 68 eval.case, eval.done
and run.end, all with the same run_id, the calls of each case under its case id, and no secret.
From ask.done alone: total time p50 1,399 ms and p95 1,793 ms, retrieval p50 415 ms and p95
935 ms (local Postgres, Voyage query embedding, no rerank). Scores against the DC-15 run:
faithfulness 0.957 in both, correctness 0.667 against 0.702, 5 scores worse and 2 better. This
change only adds logging, so these differences are run-to-run noise of the answers and the
judge, a useful size to keep in mind: about 0.03 in correctness and a handful of questions per
run.

## Judge calibration: 50 frozen answers, human labels, Cohen's kappa with a bootstrap interval (DC-17)

**What:** the judge is measured against labels written by hand (SCOPE.md). Three tools:
- `evals.build_calibration_set` freezes 50 answers into `evals/calibration/answers_v1.jsonl`:
  question, reference answer, the service's answer and the full text of the 5 sources it was
  given, taken from the database by the chunk ids in the run logs (DC-16). Stored rather than
  rebuilt, so every judge and rubric version grades the same material.
- `evals.label` shows one answer at a time and saves each label as it is typed into
  `labels_v1.jsonl`. It never shows the judge's verdict, so it cannot sway the labeller.
- `evals.calibrate` grades the set with a judge and rubric and reports, per metric, Cohen's
  kappa with a 95% bootstrap interval, plain agreement, the four (dis)agreement counts and every
  disagreement with the judge's reasoning and the labeller's note. `--repeats 2` measures how
  often the judge repeats its own verdict, since it has no temperature.

**Choice of the 50 answers:** answered answers only, one per golden question, from the
`vector` and `vector_rerank` reports. Judge fails are rare (2 faithfulness fails in 47 answers in
one run), and kappa needs both classes, so every question with a judge fail is kept and the rest
is filled at random. The order is shuffled with a fixed seed so the fails are not grouped. This
oversampling makes the set a test of the judge, not an estimate of the service's pass rate.

**Why kappa and not plain agreement:** when most answers pass, a judge that always says "pass"
agrees most of the time. Kappa subtracts the agreement expected from the two pass rates. With 50
answers it moves noticeably with one disagreement, so the interval is part of the result.
Kappa, the confusion counts and the bootstrap are about 60 lines in `evals/agreement.py`, tested
on hand-worked examples, instead of scikit-learn for one function.

**Labels follow rubric `answer_v2`:** correctness fails only a missing or wrong core fact, not a
missing supporting fact. The same labels then measure both rubrics: kappa of `answer_v1`
(before) and `answer_v2` (after), and later other judge models.

**Alternatives considered:**
- A random sample of all answers: an honest pass rate, but with 2-4 faithfulness fails kappa is
  close to meaningless.
- Labelling in a spreadsheet or by editing JSON: easier to show the judge's verdict by mistake,
  and no check that every label is p or f.
- Two labellers and inter-annotator kappa: the right method, but this is a solo project; the
  limit is stated in the README instead.

**Results (2026-12-04).** The labels in `labels_v1.jsonl` were drafted by Claude, without the
judge's verdicts, then reviewed by me case by case with `evals.label --review`; I kept every
draft. Judge: Claude Haiku 5.5, effort low.

| Rubric | faithfulness kappa [95% CI] | agreement | correctness kappa [95% CI] | agreement |
|---|---|---|---|---|
| `answer_v1` (before) | 0.789 [0.000, 1.000] | 0.979 | 0.142 [0.046, 0.279] | 0.480 |
| `answer_v2` (after) | 0.647 [0.000, 1.000] | 0.959 | 0.603 [0.286, 0.865] | 0.880 |

- Correctness: the core/supporting split lifts kappa from 0.14 to 0.60, and the intervals do not
  overlap. With v1 the judge failed 26 of the 50 answers that the labels pass; with v2, 6.
- Every remaining disagreement goes one way: the judge fails, the label passes. The judge is
  still stricter, mostly on what counts as an explicitly asked part of the question (K12, K13,
  K23, K50) and on details it treats as core (K04 `optional:`, K16 the Java 25 note).
- Faithfulness: only 3 answers fail in the labels, so its kappa is unstable (the interval spans
  0 to 1); the change between the rubrics is noise, as the faithfulness prompt is the same in
  both. One or two replies per run were unreadable JSON (judge errors, left out).
- Consistency (v2, the same judge twice): the same verdict on 95.7% of faithfulness and 94.0% of
  correctness grades, so about 3 of 50 correctness verdicts flip with no change.
- Cost: $0.04 for one pass over the set, $0.09 for two.

Next: other judge models on the same labels. A rubric change tuned on these disagreements would
fit this set; it needs new labelled answers to be measured fairly.

## Judge model chosen by calibration: Qwen4 35B A3B (DC-18)

**What:** five judge models graded the same 50 labelled calibration answers (DC-17) with rubric
`answer_v2`, twice each (`evals.calibrate --repeats 2 --judge-model ... --judge-routing-provider
...`), pinned to the model's own provider where OpenRouter has one. `evals.compare_judges` puts
the reports in one table. The answer model is Gemini, so no Gemini judge was tried.

**Rule, fixed before the runs:** a judge qualifies with correctness kappa at least 0.60 (Haiku
5.5, the judge it would replace), at most 2 unreadable replies and at least 90% of its
correctness verdicts repeated on the second run. The cheapest qualifying judge is chosen.
Faithfulness is shown but does not decide: with 2 failing answers in the labels its kappa says
little.

| Judge (provider) | correctness kappa [95% CI] | agreement | faithfulness kappa | judge errors | same verdict twice | cost per pass | qualifies |
|---|---|---|---|---|---|---|---|
| qwen/qwen4-35b-a3b (Alibaba) | 0.778 [0.379, 1.000] | 0.96 | 0.485 | 2 | 0.979 | $0.014 | yes |
| deepseek/deepseek-v4-flash (DeepInfra fp8) | 0.455 [0.053, 0.765] | 0.86 | 0.291 | 0 | 0.917 | $0.017 | no |
| anthropic/claude-haiku-5.5 (Anthropic) | 0.603 [0.286, 0.865] | 0.88 | 0.647 | 1 | 0.940 | $0.047 | yes |
| openai/gpt-5.6-luna (OpenAI) | 0.513 [0.171, 0.805] | 0.86 | 0.729 | 1 | 0.940 | $0.047 | no |
| anthropic/claude-sonnet-5.5 (Anthropic) | 0.898 [0.627, 1.000] | 0.98 | 0.645 | 0 | 1.000 | $0.833 | yes |

**Result:** Qwen4 35B A3B is the default judge now (`JUDGE_MODEL`, pinned to `alibaba`). It
qualifies at the limit of 2 unreadable replies, and costs a third of Haiku.

**What the numbers do not say:**
- With 50 answers the intervals overlap for every pair except DeepSeek and Sonnet, so the
  ranking of Qwen, Haiku and Luna is not settled by this set; the rule picks among the
  qualifiers by cost for that reason.
- Sonnet agrees best and never changes its correctness verdict, but costs 60 times Qwen. The
  labels were drafted by a Claude model before review, which may favour Claude judges; Qwen,
  from another family, agreeing better than Haiku argues against that being the whole story.
- DeepSeek V4 Flash, at effort low, once spent its whole 2,048-token budget on reasoning and
  returned no text. Such a reply now counts as a judge error (`EmptyCompletionError`) instead of
  stopping the run. GPT-5.6 Luna is limited to 20 requests a minute for a new OpenRouter account;
  `--requests-per-minute` paces the calls.
- Two of Qwen's 100 replies were not valid JSON. If that grows, OpenRouter's structured outputs,
  which Qwen supports, can force the reply format.

Cost of the comparison: about $1.95, most of it Sonnet ($1.67).

**Answer evals with the new judge** (golden v2, rubric `answer_v2`; each run also generates the
answers again, so a change mixes judge and answer noise):

| Variant | Judge | faithfulness | correctness | on answered | "not found" on answerable | refusal | judge cost |
|---|---|---|---|---|---|---|---|
| vector | Haiku 5.5 (DC-16) | 0.957 | 0.667 | 0.809 | 10 | 1.000 | $0.042 |
| vector | Qwen4 35B A3B | 0.979 | 0.696 | 0.848 | 10 | 1.000 | $0.015 |
| vector_rerank | Haiku 5.5 (DC-17) | 0.960 | 0.737 | 0.824 | 6 | 1.000 | $0.047 |
| vector_rerank | Qwen4 35B A3B | 0.980 | 0.821 | 0.920 | 6 | 1.000 | $0.016 |

Qwen passes more answers than Haiku (5 and 7 better, 2 and 1 worse per question), which is
what the calibration showed: Haiku failed answers the labels pass. These reports are the new
baselines. The gap between vector and vector_rerank (0.70 and 0.82 correctness) is wider than
with Haiku; it is one run each, and the default variant stays vector until the paired
comparison with repeated runs.

## Answer model kept by evals: Gemini 3.5 Flash-Lite (DC-19)

**What:** four cheap answer models from outside the judge's family (Qwen) answered golden v2
with the same retrieval (`vector`, top 5), prompt `answer_v1` and judge (Qwen4 35B A3B, rubric
`answer_v2`): `run_answer_evals --llm-model ... --llm-routing-provider ...`, pinned to the
model's own provider where there is one, reasoning effort `minimal`. `compare_answer_models`
puts the reports in one table; reports now also record each answer's service latency.

**Rule, fixed before the runs:** refusal 1.0 (a hard project rule: no answer from general
knowledge to a question the docs do not answer), faithfulness at least 0.95, correctness at
least 0.67 (Gemini with the Qwen judge, 0.696, minus run-to-run noise) and p95 service latency at
most 4 s. The cheapest qualifying model per question is chosen.

| Answer model (provider) | correctness | on answered | faithfulness | refusal | "not found" on answerable | p50 / p95 ms | cost per question | qualifies |
|---|---|---|---|---|---|---|---|---|
| deepseek/deepseek-v4-flash (DeepInfra, effort `none`) | 0.947 | 0.964 | 0.700 | 0.636 | 1 | 2096 / 4559 | $0.00009 | no |
| z-ai/glm-5.3-flash (Z.AI) | 0.893 | 0.943 | 0.852 | 1.000 | 3 | 3706 / 6634 | $0.00046 | no |
| openai/gpt-5.6-luna (OpenAI) | 0.911 | 0.944 | 0.855 | 1.000 | 2 | 2563 / 4340 | $0.00080 | no |
| google/gemini-3.5-flash-lite (Google AI Studio) | 0.737 | 0.913 | 0.978 | 1.000 | 11 | 1208 / 1765 | $0.00104 | yes |

**Result:** Gemini 3.5 Flash-Lite stays the answer model; its report is the new `vector`
baseline (now with latency).

**What the table shows:** a trade between answering and staying inside the sources. The other
models answer more often (1-3 "not found" against Gemini's 11) and get more questions right,
but one answer in six or seven adds a claim the sources do not hold, and they are 2-4 times
slower. DeepSeek, the cheapest and the most often right, also answered 4 of the 11 questions the
docs do not answer. A service whose point is cited answers from the docs cannot trade that for
correctness. Gemini's low correctness comes mostly from its "not found" answers to answerable
questions, which is the `answer_v2` prompt task, not a reason to change the model.

**Notes:**
- DeepSeek V4 Flash at effort `minimal` spent its whole 1,024-token budget on reasoning and
  returned no text, which stops an eval run; it was run again with effort `none`, so its row has
  a different setting from the others.
- One run per model. Differences of a few hundredths in correctness are within noise, but the
  faithfulness and refusal gaps are far larger.
- No free model: with less than $10 of credits bought, free models allow 50 requests a day, and
  one run needs 68 answers.

Cost of the comparison: about $0.30.

## Answer prompt v2 rejected by the rule fixed before the runs (DC-20)

**What:** `answer_v2` keeps every rule of `answer_v1` and adds three: answer the part of a
question the sources cover and say what is not covered; answer from the sources when the
question names a tool they do not mention; treat a source that explains the cause or fix of a
described problem as an answer. Measured on golden v2, `vector`, Gemini Flash-Lite, judge Qwen.

**Rule, fixed before the runs:** adopt only if refusal is 1.000 and faithfulness at least 0.95
in both v2 runs, and mean correctness beats v1 by more than 0.03.

| Run | correctness | on answered | faithfulness | refusal | "not found" on answerable |
|---|---|---|---|---|---|
| answer_v1 (DC-19 baseline) | 0.737 | 0.913 | 0.978 | 1.000 | 11 |
| answer_v2, run 1 | 0.782 | 0.843 | 0.927 | 0.818 | 4 |
| answer_v2, run 2 | 0.778 | 0.857 | 0.981 | 0.818 | 5 |

**Result: rejected, `answer_v1` stays.** Correctness rose by about 0.04 (G22, G38, G46, G53, G60
and G66 now answered and correct; "not found" on answerable questions fell from 11 to 4-5), but
refusal fell to 0.818 in both runs and faithfulness to 0.927 in one.

**Why refusal fell:** for G51 (Spring Cloud Gateway) and G70 (Resilience4j) the model did
refuse, with the exact sentence, and then added one: "The provided sources do not mention ...".
`parse_answer` recognises a refusal only when the whole answer is that sentence, so these count
as answers. The new instruction to say what the sources do not cover leaked into refusals.

**Why faithfulness fell:** partial answers bring new claims: a value format the sources do not
use (G13 `expireAfterAccess=10m`), "the sources do not mention RestClient" when one does (G68),
"layertools has been replaced" (G67). Saying what the sources lack is itself a claim the judge
checks.

**Also seen:** the second v1 baseline run stopped when Gemini returned no text once
(`finish_reason=length` at 1,024 tokens with effort `minimal`), so only one v1 run exists. In
the API that is a 503; how often it happens is unmeasured.

**Next:** two separate changes, each measured: (1) recognise a refusal that starts with the
exact sentence and cites nothing, which is a code decision about what counts as refusing;
(2) an `answer_v3` that keeps the partial-answer rule but forbids anything after the refusal
sentence and claims about what the sources lack unless needed. The prompt file `answer_v2.txt`
stays as a used version.

## A refusal may carry an explanation; an empty answer is scored, not fatal (DC-21)

**Refusal:** `parse_answer` counted an answer as a refusal only when the whole text was the
not-found sentence. With `answer_v2` the model refused G51 and G70 and then added "The provided
sources do not mention ...", which made refusal look broken although the behaviour was right. A
refusal is now an answer that starts with the exact sentence and cites nothing. One that goes on
to cite sources states facts from them, so it is an answer and its citations are checked. The
text is kept as written, so the API still shows the explanation. Re-parsing every stored report
changes only those two answers in the `answer_v2` report; the decision on `answer_v2` stands,
because its faithfulness fell below 0.95 in one run.

**Empty answer:** when the answer model returns no text (`EmptyCompletionError`, reasoning used
the output budget), the answer evals now record an empty answer instead of stopping: a wrong
answer for an answerable question, a missed refusal for a question the docs do not answer,
nothing to judge, and a count in the report. The API still returns 503 for it.

**Check:** `run_answer_evals --variant vector` (answer_v1, Gemini, judge Qwen) against the DC-19
baseline: correctness 0.745 (was 0.737), faithfulness 1.000 (0.978), refusal 1.000, 9 "not
found" on answerable questions (11), no empty answers, p95 1,660 ms. Three questions better and
one worse (G37), within run-to-run noise. Cost about $0.08.

## Eval gate in CI: fresh ingest, both evals, thresholds and the questions that got worse (DC-22)

**What:** `.github/workflows/evals.yml` runs on pull requests that touch retrieval, generation,
ingestion, embeddings, config, prompts or evals, and on demand. It starts Postgres with pgvector,
downloads the pinned docs (cached by the hash of `config.py`, which pins version and checksums),
ingests them, runs `run_evals --variant vector` and `run_answer_evals --variant vector` on
golden v2, then `evals.check_thresholds`. Reports and run logs are uploaded as an artifact.

**Thresholds** (`evals/thresholds.yaml`, agreed with Daniel; changed only with his OK): recall@5
at least 0.92 and MRR at least 0.75 (baseline 0.947 and 0.786), faithfulness at least 0.93,
correctness at least 0.68, refusal exactly 1.0, at most 2 empty answers. The answer margins are
about twice the run-to-run noise measured in DC-16 and DC-20; refusal has no margin because
answering from general knowledge breaks a project rule.

**Regressions are listed even when the gate passes:** `check_thresholds` reads the same reports
from the base branch (`git show origin/main:...`) and lists, question by question, retrieval ranks
that dropped and answer scores that went from pass to fail, in the job summary.

**Why a fresh ingest instead of a stored database:** the corpus is 518 chunks; embedding it costs
about a cent and takes minutes, and it tests the ingestion code too. A database dump would be one
more artifact to version and keep in sync with the chunker.

**Cost and limits:** about $0.10 and 20 minutes per run; a newer push cancels a running one. One
run per pull request, so a result near a threshold can fail on noise: re-run the job before
changing anything. Without `evals/bootstrap.py` the comparison with main is per question, with no
confidence interval. For the gate to block merging, `evals` must be a required check on `main`
(a repository setting).

**Skipped, not absent, on other pull requests:** the workflow first had a path filter on the
trigger. With `evals` required, a pull request that changes only docs or tests would then never
get the check and could not be merged. Now the workflow runs on every pull request: a small
`changes` job diffs the merge commit against the base branch with the same paths, and the paid
`evals` job runs only when one of them changed. A skipped job counts as passed for a required
check. A third-party paths-filter action would do the same with one more dependency to pin.

**Alternatives considered:**
- A nightly run on main only: cheaper, but a broken prompt would be merged first and found later.
- Retrieval evals only in CI: free of LLM costs, but blind to prompt and answer model changes,
  which is where most regressions in this project happened.

**Found by the broken-prompt demo:** the first demo run (pull request #22) stopped before the
gate: grading one of the long, unsourced answers, the judge returned no text, and the
`EmptyCompletionError` stopped the answer evals, so the summary with the thresholds and the worse
questions was never written. DC-18 had made `calibrate` count such a reply as a judge error, but
not the answer evals. `Judge.grade` now does it for both, and the separate wrapper in `calibrate`
is gone.

**The broken-prompt demo, after the fix** ([run](https://github.com/daniel111s/docs-copilot/actions/runs/47783252918),
pull request #22, closed without merging): a prompt that tells the model to answer from its own
knowledge, cite nothing and always answer. The gate failed on faithfulness 0.353 (threshold 0.93)
and refusal 0.364 (threshold 1.0) and listed 35 questions that got worse than on main. Retrieval
did not change (recall@5 0.947, MRR 0.794). Correctness stayed at 0.745, the same as on main:
answers from general knowledge are often right, so correctness alone would have let this prompt
through. Faithfulness and refusal are the metrics that catch an answer that does not come from
the docs.

## Tracing: OpenTelemetry SDK to Langfuse over OTLP/HTTP (DC-23)

**What:** every question is one trace: a root span `ask` with `retrieve` and `generation` inside
(`generation/answer.py`). The generation span carries the model, input and output tokens
(thinking counted as output, as it is billed) and the cost from OpenRouter, under OpenTelemetry's
`gen_ai.*` names, which Langfuse reads as a generation with usage and cost. Spans are exported by
`telemetry.py` to `{LANGFUSE_HOST}/api/public/otel/v1/traces` with Basic auth and the
`x-langfuse-ingestion-version: 4` header (Langfuse's OTel docs). Without the keys tracing is off.
Log lines written inside a span carry its `trace_id`, so a line in `runs/*.jsonl` or Cloud
Logging leads to its trace.

**Dependencies:** `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`
(Langfuse accepts OTLP over HTTP only, not gRPC).

**Privacy:** the question and answer text go to Langfuse only with `LOG_QUESTIONS=true`, the same
rule as the logs; otherwise the trace has the question's length and a short checksum.

**FastAPI's own tracing is off:** FastAPI 0.165 traces every request and dependency call by itself
once OpenTelemetry is installed. With Cloud Run health checks that would be a stream of empty
traces, so `FastAPI(telemetry=...)` turns it off; the `ask` span is the trace.

**Alternatives considered:**
- Langfuse's Python SDK: less code for the attributes, but ties the code to one vendor; with plain
  OTel another backend (Cloud Trace, Tempo) is a different endpoint.
- OpenLLMetry or other auto-instrumentation: it patches known SDKs, and the LLM client here is
  plain httpx, so it would see only HTTP calls, not tokens or cost.
- Only the JSON logs (DC-16): they already have tokens, cost and latency per question, but no
  view of the steps of one request and no dashboard.

## Deploy: one container on Cloud Run, Postgres on Neon's free plan (DC-24)

**What:** a two-stage `Dockerfile` (uv installs the locked dependencies; the final image is
`python:3.12-slim` with the virtualenv and `prompts/` only, running as a user without root) and
`.github/workflows/deploy.yml`, which on a push to main builds the image, pushes it to Artifact
Registry tagged with the commit, deploys a new Cloud Run revision and checks `GET /health`. The
cloud resources are created in `ai-platform-infra`; docs/deploy.md lists them.

**Database on Neon, not Cloud SQL:** the data is 518 chunks, a few MB. The smallest Cloud SQL
instance runs all the time, about $9-10 a month, for no gain at this size. Neon's free plan
(checked 2026-12-07 on neon.com/pricing: 1 GB per project, 100 CU-hours a month, pgvector, free
projects are not paused for inactivity) is enough with room to spare. Costs of that choice, kept
visible: the compute suspends after 5 minutes idle, so the first question after a pause waits for
it to wake up (to be measured for the README); the connection goes over the internet, so it uses
TLS with `sslmode=verify-full` (certificate and host name checked) and the password lives only in
Secret Manager. Moving to Cloud SQL means changing `DATABASE_URL`, not code.

**The service reads with a read-only role:** the API only selects from `chunks`, so its database
role has `SELECT` on that table and nothing else. Ingestion uses the owner role, from a laptop.

**Workload Identity Federation, not a service account key:** GitHub's OIDC token for main of
this repository is exchanged for short-lived credentials of a deploy account. No long-lived key
is stored in GitHub, and other repositories or branches cannot deploy.

**Public URL without authentication** (authentication is out of scope): at most one instance,
the question length limit, and a credit limit on the OpenRouter key cap what a stranger can
spend.

**Alternatives considered:**
- Cloud SQL: all in GCP and no database password over the internet (built-in Cloud SQL
  connection), but a fixed monthly cost for an idle demo.
- Supabase free plan: pauses projects after a week without activity, so the public URL would
  stop answering.
- Building with Cloud Build or `gcloud run deploy --source`: one tool less, but the image would
  be built outside the workflow that the rest of CI uses, with no layer cache shared with it.

## Results for the README: every variant answered, latency measured on the public URL (DC-25)

**What:** answer evals (golden v2, rubric `answer_v2`, Qwen judge) for the variants that had none,
and `vector_rerank` again so every row comes from the same code; and `evals/latency_probe.py`,
which sends the 68 golden v2 questions to the deployed `/ask` one at a time and times each on
the client. `evals/readme_tables.py` prints the README tables from the reports.

**Result (2026-12-08):**

| Variant | recall@5 | MRR | faithfulness | correctness |
|---|---|---|---|---|
| vector (default) | 0.947 | 0.786 | 1.000 | 0.745 |
| hybrid | 0.895 | 0.753 | 0.978 | 0.714 |
| hybrid_rerank | 1.000 | 0.909 | 0.980 | 0.873 |
| vector_rerank | 1.000 | 0.909 | 0.942 | 0.875 |

- The reranker variants answer correctly about 13 points more often than `vector`, because every
  expected source is in their top 5. One run each, with answer and judge noise mixed in.
- `vector_rerank` faithfulness fell from 0.980 (2026-12-04) to 0.942 on three answers that add a
  detail from outside the sources (G22 a container image tag, G67 a history claim, C13 a link
  between two templates). Same retrieval, new answers: this is answer noise, not a retrieval change.
- Latency on Cloud Run (67 warm requests): p50 888 ms, p95 1388 ms, about $0.001 per question for
  the answer model. The first request (1891 ms) was not a cold start: the instance was still up
  about 7 minutes after the last request.
- Cold start, measured with `GET /health` (free) after about 36 idle minutes: 18.5 s for the first
  request, 0.12 s for the next. The Cloud Run log shows where it goes: the instance starts at
  20:39:40.9, the Python process at 20:39:57.9 (about 17 s for the image and the imports), and
  the app is ready at 20:39:58.9 (about 1 s, database pool and tracing included). Startup of the
  container, not the database, is the part worth shortening later.
  **Update (DC-26):** two more cold starts of the same code took 13.4 s and 6.9 s, so 18 s was
  the slow end of a wide range, not a fixed cost (see "Cold start: the anthropic SDK left out of
  the API").

**Decision:** the default stays `vector`. Switching to a rerank variant changes retrieval, so it
needs the paired comparison with repeated runs and `evals/bootstrap.py`, which this task does not
cover. The README reports all four rows and says which one is deployed.

**Alternatives considered:**
- Latency from the answer eval reports: they time only the model call, not retrieval, the
  network or Cloud Run.
- Latency from Cloud Run request logs: server-side only, and not reproducible from this repo.

## Cold start: the anthropic SDK left out of the API, startup timed in the log (DC-26)

**What:** `generation/llm_client.py` imports the `anthropic` SDK only where a Claude client is
built or used. The SDK is the fallback judge client and the API never calls it, but the import at
the top of the module took about 0.9 s of the API's 1.1 s of imports on a Mac. `service.start` now
logs `import_ms` (from the first import of the package) and a new `service.ready` logs
`startup_ms` (prompt, tracing, database pool, clients), so a cold start splits into container,
imports and app startup.

**Results** (Cloud Run, 1 vCPU, startup CPU boost on in both; times from the Cloud Run log, instance
start to app ready):

| Code | Start reason | Instance start to uvicorn | of which imports | App startup | Total |
|---|---|---|---|---|---|
| before | deployment | 10.5 s | - | 2.9 s | 13.4 s |
| before | first request after idle | 17.0 s | - | 1.0 s | 18.1 s |
| before | first request after idle | 5.6 s | - | 1.3 s | 6.9 s |
| after | deployment | 4.8 s | 3.5 s | 1.1 s | 5.9 s |
| after | first request after idle | 4.6 s | 3.2 s | 1.1 s | 5.7 s |
| after | first request after idle | 4.4 s | 3.1 s | 1.0 s | 5.4 s |

- Locally the import of `docs_copilot.api.main` fell from 1.1 s to 0.42 s.
- On Cloud Run the three starts after the change took 5.4-5.9 s; the three before took 6.9-18.1 s.
  With three starts on each side this shows a narrower range, not a measured mean improvement:
  the slow starts before the change were mostly time before Python ran, which the change does not
  touch, and could have been platform noise.
- The imports are still about 3.2 s on Cloud Run, eight times the local time. They are now the
  largest part of a cold start; the container and interpreter take about 1.3 s.
- Startup CPU boost was already on: `gcloud run deploy` enabled it when the service was created.

**Stopped here.** Shortening the remaining imports (FastAPI, pydantic, OpenTelemetry, psycopg)
would mean lazy imports across the service for about a second or two of a cold start that only
the first visitor after an idle period sees. The project is about answer quality, so this is
not pursued.

**Alternatives considered:**
- `min-instances=1`: no cold start at all, but one instance billed all the time for a demo
  service.
- Removing ingestion-only packages (`tokenizers`, `beautifulsoup4`) from the image: Cloud Run
  streams images, so a smaller image is not a measured gain here, and the API does not import them.
- More cold-start samples by forcing deployments: more precise, but not worth more tooling.

## vector_rerank deployed after a paired comparison with vector (DC-27)

**What:** `evals/bootstrap.py` computes a paired bootstrap: per question, the candidate's score
minus the baseline's, averaged, with a 95% percentile interval over 10,000 resamples of the
questions (fixed seed). `evals/compare_variants.py` runs it for recall@5, MRR, faithfulness and
correctness on two variants' committed reports, using only the questions scored in both, and
lists the questions that got worse. It reads files only, so it costs nothing.

**Rule, fixed before the comparison was run:** switch the default to `vector_rerank` only if the
correctness interval lies entirely above zero, recall@5 and MRR are not worse, and
`vector_rerank` keeps faithfulness at least 0.93 and refusal at 1.0.

**Result** (reports `answers_*_golden_v2.json` and `retrieval_*_golden_v2.json`, one run each):

| Metric | Pairs | vector | vector_rerank | Difference | 95% CI |
|---|---|---|---|---|---|
| recall@5 | 57 | 0.947 | 1.000 | +0.053 | [+0.000, +0.123] |
| MRR | 57 | 0.786 | 0.909 | +0.124 | [+0.041, +0.208] |
| faithfulness | 46 | 1.000 | 0.957 | -0.043 | [-0.109, +0.000] |
| correctness | 54 | 0.741 | 0.870 | +0.130 | [+0.019, +0.241] |

- Correctness: 9 questions better, 2 worse (G38, G69). Six of the nine (G01, G22, G41, G46, G49,
  G66) were "not found" with `vector`: the right chunk was retrieved but ranked too low, and the
  reranker moved it up. That matches DC-11, which found every expected source in the vector top 20.
- Faithfulness: two answers worse (C13, G67), both adding a detail from outside the sources. The
  interval touches zero, and earlier `vector_rerank` runs with the same judge scored 0.980, so
  this is likely answer noise; the gate keeps watching it.
- Refusal stays 1.0 in both.

**Decision:** every condition holds, so `RETRIEVAL_VARIANT` defaults to `vector_rerank`
(`config.py`). The API, the command line and the eval gate in CI now use it: `evals.yml` runs
`vector_rerank`, and `evals/thresholds.yaml` reads its reports (paths changed with Daniel's OK;
the threshold values are the ones agreed in DC-22). Each question makes
one more call, to Voyage `rerank-3` (about $0.0015 per question after the free tokens, DC-12);
the latency in the README was measured with `vector`.

**Limits:** the interval covers the choice of questions, not run-to-run noise in the answers:
each variant has one report. The percentile interval is used instead of BCa: with 54-57 pairs and
scores of 0 and 1 the two differ little, and the percentile method is a few lines anyone can
check.

**Alternatives considered:**
- Repeated paid runs of both variants before deciding: would cover answer noise, at about $0.15
  a pair of runs. The eval gate runs `vector_rerank` on every relevant pull request, which adds a
  fresh run each time.
- `hybrid_rerank`: the same retrieval scores as `vector_rerank` (DC-12) with one more query per
  question, so nothing to gain.
- A significance test (McNemar) on the pass/fail pairs: answers yes or no, while the interval
  also shows how large the gain may be.

## Latency of vector_rerank on the public URL (DC-28)

**What:** `evals/latency_probe.py --limit 10` against the deployed service after the switch to
`vector_rerank` (2026-12-09), about $0.01 for the answer model. The report is
`evals/reports/latency_vector_rerank_golden_v2.json`; `latency_golden_v2.json` keeps the 68-question
`vector` run from DC-25.

**Result:** the first request took 9.1 s (the service had been idle since the deploy, so a cold
start plus the answer). Over the next 9 requests p50 1344 ms and p95 1838 ms. On the same 9
questions in the DC-25 run (`vector`):

| | median total | median retrieval | median model call |
|---|---|---|---|
| vector (DC-25) | 904 ms | 203 ms | 616 ms |
| vector_rerank | 1344 ms | 590 ms | 749 ms |

The reranker adds about 0.4 s to retrieval. The model call difference is two runs a day apart on a
shared provider, not something the reranker causes.

**Decision:** the README shows both rows and the number of requests behind each. About 0.4 s more
per answer is the price of +0.13 correctness (DC-27).

**Alternatives considered:**
- All 68 questions, as in DC-25: a tighter p95 for about $0.15 more in rerank and answer calls;
  10 questions answer the question that matters here, how much the reranker adds.
