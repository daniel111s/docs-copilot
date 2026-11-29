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

**Decision:** keep the rule "a new h2 always starts a new chunk" for now.

**Why:**
- There is no retrieval metric yet. Merging short h2 sections would mix two topics in one chunk,
  which may also hurt retrieval, and that cannot be judged without numbers.
- Once the golden dataset exists, both variants are compared on recall@5. That is a cheap
  experiment: re-ingestion takes seconds.
- Small chunks are not broken chunks: no code block or table is split (checked on all pages).

**Alternative:** merge consecutive short h2 sections until the chunk reaches min_tokens.
Fewer small chunks, but chunks that cover two topics.
