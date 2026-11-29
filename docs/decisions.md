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
