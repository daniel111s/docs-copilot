"""The FastAPI app: POST /ask answers a question, GET /health checks the database.

Run locally: uv run uvicorn docs_copilot.api.main:app --reload

Everything expensive to create (the HTTP client, the database pool, the prompt) is created once
in `lifespan`, at startup, and shared by all requests. Endpoints get what they need through
small dependency functions, which tests replace with fakes (app.dependency_overrides).
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import httpx
import psycopg
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.telemetry import TelemetryConfig
from psycopg_pool import AsyncConnectionPool

from docs_copilot import IMPORT_STARTED
from docs_copilot.api.models import AskRequest, AskResponse, to_response
from docs_copilot.config import Settings, get_settings
from docs_copilot.embeddings import EmbeddingError, QueryEmbedder, create_query_embedder
from docs_copilot.generation.answer import AskResult, answer_question
from docs_copilot.generation.citations import InvalidCitationError
from docs_copilot.generation.llm_client import LLMClient, LLMError, create_llm_client
from docs_copilot.generation.prompt import load_prompt
from docs_copilot.logging_setup import configure_logging, log_event, log_fields, request_context
from docs_copilot.retrieval.rerank import Reranker, RerankError, create_reranker
from docs_copilot.retrieval.variants import retrieve_with_variant
from docs_copilot.retrieval.vector import RetrievedChunk
from docs_copilot.run_context import git_state, settings_snapshot
from docs_copilot.telemetry import configure_tracing, shutdown_tracing

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 60.0
POOL_MIN_SIZE = 1
POOL_MAX_SIZE = 4
POOL_STARTUP_TIMEOUT_SECONDS = 10.0

# What an endpoint calls: question in, answer out. Tests pass a fake with the same shape.
Answerer = Callable[[str], Awaitable[AskResult]]
DatabaseCheck = Callable[[], Awaitable[None]]


@dataclass(frozen=True)
class Services:
    """The shared objects built at startup."""

    pool: AsyncConnectionPool[psycopg.AsyncConnection]
    embedder: QueryEmbedder
    reranker: Reranker
    llm: LLMClient
    system_prompt: str
    settings: Settings

    async def answer(self, question: str) -> AskResult:
        return await answer_question(
            question,
            retrieve=self.retrieve,
            llm=self.llm,
            system_prompt=self.system_prompt,
            max_output_tokens=self.settings.llm_max_output_tokens,
            log_question=self.settings.log_questions,
        )

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        # The connection goes back to the pool when this block ends, before the slow LLM call.
        async with self.pool.connection() as connection:
            return await retrieve_with_variant(
                self.settings.retrieval_variant,
                connection,
                self.embedder,
                self.reranker,
                question,
                corpus_version=self.settings.spring_boot_version,
                k=self.settings.retrieval_top_k,
            )

    async def check_database(self) -> None:
        async with self.pool.connection() as connection:
            await connection.execute("SELECT 1")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it at shutdown."""
    # The cold start in three parts, read from the log: the container and uvicorn start before
    # the first line, import_ms is our package and its dependencies, startup_ms is the work
    # below (prompt, tracing, database pool, clients).
    startup_started = time.perf_counter()
    configure_logging(console="json")  # Cloud Run sends stdout to Cloud Logging, line by line
    settings = get_settings()
    log_fields(
        logger,
        "service.start",
        git_state()
        | {
            "settings": settings_snapshot(settings),
            "import_ms": round((startup_started - IMPORT_STARTED) * 1000),
        },
    )
    system_prompt = load_prompt(settings.prompts_dir, settings.answer_prompt_version)
    tracer_provider = configure_tracing(settings)
    try:
        async with (
            httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as http,
            AsyncConnectionPool(
                settings.database_url,
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                open=False,  # opened by `async with`, inside the running event loop
                check=AsyncConnectionPool.check_connection,  # skip connections the server dropped
            ) as pool,
        ):
            # Fail at startup, not on the first question, when the database cannot be reached.
            await pool.wait(timeout=POOL_STARTUP_TIMEOUT_SECONDS)
            app.state.services = Services(
                pool=pool,
                embedder=create_query_embedder(settings, http),
                reranker=create_reranker(settings, http),
                llm=create_llm_client(settings, http),
                system_prompt=system_prompt,
                settings=settings,
            )
            startup_ms = round((time.perf_counter() - startup_started) * 1000)
            log_event(logger, "service.ready", startup_ms=startup_ms)
            yield
    finally:
        shutdown_tracing(tracer_provider)  # send the spans still waiting


# FastAPI's built-in OpenTelemetry is off: it would trace every request, health checks
# included, and every dependency call. The trace that matters is the question's own ("ask",
# generation/answer.py), set up by telemetry.py.
NO_FASTAPI_TELEMETRY: TelemetryConfig = {
    "tracing": False,
    "operation_spans": False,
    "metrics": False,
    "logs": False,
    "auto_configure": False,
}

app = FastAPI(title="docs-copilot", lifespan=lifespan, telemetry=NO_FASTAPI_TELEMETRY)


@app.middleware("http")
async def tag_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id: every line logged while it runs carries it, and the response
    returns it in X-Request-ID, so a user's report can be matched with the logs.

    A middleware, not a dependency: plain dependencies can run in a thread pool, where the id
    set in the context would not reach the endpoint.
    """
    request_id = uuid.uuid4().hex
    with request_context(request_id):
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def get_services(request: Request) -> Services:
    services = request.app.state.services  # app.state is untyped, hence the check below
    if not isinstance(services, Services):
        raise RuntimeError("services are missing: the app did not run its startup")
    return services


# Annotated[type, Depends(f)] tells FastAPI: before calling the endpoint, call f and pass its
# result in. f can depend on other functions the same way.
SharedServices = Annotated[Services, Depends(get_services)]


def get_answerer(services: SharedServices) -> Answerer:
    return services.answer


def get_database_check(services: SharedServices) -> DatabaseCheck:
    return services.check_database


@app.post("/ask")
async def ask(body: AskRequest, answer: Annotated[Answerer, Depends(get_answerer)]) -> AskResponse:
    return to_response(await answer(body.question))


@app.get("/health")
async def health(
    check_database: Annotated[DatabaseCheck, Depends(get_database_check)],
) -> JSONResponse:
    try:
        await check_database()
    except psycopg.Error:
        logger.exception("health check: database is not reachable")
        return JSONResponse(status_code=503, content={"status": "database unavailable"})
    return JSONResponse(content={"status": "ok"})


# Errors from the pipeline become clear HTTP answers instead of a bare 500. The details go to
# the log only: messages from other services can contain hosts, quotas or request data.


@app.exception_handler(InvalidCitationError)
async def made_up_citation(request: Request, error: InvalidCitationError) -> JSONResponse:
    logger.error("model cited a source it was not given: %s", error)
    return JSONResponse(
        status_code=502,
        content={"detail": "The model cited a source that was not in its context."},
    )


@app.exception_handler(LLMError)
@app.exception_handler(EmbeddingError)
@app.exception_handler(RerankError)
@app.exception_handler(psycopg.OperationalError)
async def dependency_unavailable(request: Request, error: Exception) -> JSONResponse:
    logger.error("dependency unavailable: %s: %s", type(error).__name__, error)
    return JSONResponse(
        status_code=503,
        content={"detail": "A service the answer depends on is unavailable. Try again later."},
    )
