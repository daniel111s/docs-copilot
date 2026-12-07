# The API image for Cloud Run: uvicorn serving docs_copilot.api.main:app.
#
# Two stages. The first installs the locked dependencies and the package with uv; the second
# copies only the result onto a slim Python image, so uv, caches and build files are not shipped.
# Serving needs the code and prompts/ only: the downloaded docs and the tokenizer are used by
# ingestion, which runs outside this container.
#
# Base images are pinned by digest (the tag is a comment), like the GitHub Actions in workflows.

FROM ghcr.io/astral-sh/uv:0.9.26@sha256:9a23023be68b2ed09750ae636228e903a54a05ea56ed03a934d00fe9fbeded4b AS uv

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
# Compile .pyc files now, so the container does not do it on every cold start. Copy files out of
# uv's cache instead of linking, because the cache is not in the final image.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first, in their own layer: it is rebuilt only when uv.lock or pyproject.toml change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
# Then the package itself, not editable, so the final image does not need the source tree.
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
# A user without root rights: the service needs no more than reading its own files.
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY prompts ./prompts
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# The database connection is checked against the system's CA certificates
# (sslmode=verify-full&sslrootcert=system). psycopg's bundled libpq has its own OpenSSL, which may
# look for them elsewhere; this points it at Debian's bundle.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
USER app
# Cloud Run sets PORT (8080 by default). The shell form lets ${PORT} be read at start; exec
# makes uvicorn process 1, so it receives Cloud Run's stop signal and shuts down cleanly.
CMD exec uvicorn docs_copilot.api.main:app --host 0.0.0.0 --port ${PORT:-8080}
