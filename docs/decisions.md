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
