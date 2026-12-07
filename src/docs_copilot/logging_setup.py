"""Structured logging: one JSON object per line, tagged with the run and request it belongs to.

Code logs an event with fields instead of a sentence:

    log_event(logger, "llm.call", model="...", input_tokens=900, cost_usd=0.0003)

and the JSON formatter writes it as one line:

    {"timestamp": "...", "severity": "INFO", "logger": "...", "event": "llm.call",
     "message": "llm.call", "run_id": "...", "request_id": "...", "model": "...", ...}

Such lines can be filtered and summed with jq, pandas or DuckDB, and Cloud Logging reads them
as structured entries. The text console shows the same event as "llm.call model=... ...".

Lines logged inside a traced step also carry its trace_id (telemetry.py).

The run and request ids are not passed through every function. They live in context variables
(contextvars): set once at the start of a request or run, read by a logging filter for every
line logged inside it, also in async code, where each task gets its own copy.

Named logging_setup, not logging: a module named logging inside the package would hide the
standard library's logging module from the other modules here.
"""

import json
import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from opentelemetry import trace

# Libraries that log every request at INFO (httpx logs each URL). Only their warnings are kept.
QUIET_LOGGERS = ("httpx", "httpcore", "anthropic")

# Keys the formatter writes itself; an event field with one of these names would overwrite it.
RESERVED_FIELDS = frozenset(
    {
        "timestamp",
        "severity",
        "logger",
        "event",
        "message",
        "run_id",
        "request_id",
        "trace_id",
        "exception",
    }
)

TEXT_FORMAT = "%(asctime)s %(levelname)s %(message)s"

# Uvicorn's loggers have their own text handlers and do not pass records up. With JSON output
# they are sent to the root handler instead, so every line of the service has one format.
SERVER_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")

# Marks the handlers configure_logging adds, so a second call replaces them instead of adding
# more, and leaves other handlers alone (pytest's caplog, for example).
OWNED_BY_US = "_docs_copilot_handler"

Console = Literal["text", "json"]

run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def log_event(
    logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: object
) -> None:
    """Log a named event with its fields, e.g. log_event(logger, "rerank.call", documents=50).

    The fields go to the record under one attribute, `fields`: logging's `extra` cannot take
    names like "message", and one attribute keeps them apart from the record's own.
    """
    log_fields(logger, event, fields, level=level)


def log_fields(
    logger: logging.Logger,
    event: str,
    fields: Mapping[str, object],
    *,
    level: int = logging.INFO,
) -> None:
    """log_event with the fields in a dict, for fields built up in code before logging."""
    clashes = RESERVED_FIELDS & fields.keys()
    if clashes:
        raise ValueError(f"field names reserved by the log format: {sorted(clashes)}")
    text = " ".join([event, *(f"{name}={value}" for name, value in fields.items())])
    logger.log(level, text, extra={"event": event, "fields": dict(fields)})


def log_retry(event: str, url: str, attempt: int, problem: str, wait_s: float) -> None:
    """A warning for each retry of an HTTP call: rate limits explain slow runs."""
    log_event(
        logging.getLogger("docs_copilot.retry"),
        event,
        level=logging.WARNING,
        url=url,
        attempt=attempt,
        problem=problem,
        wait_s=wait_s,
    )


@contextmanager
def request_context(request_id: str) -> Iterator[None]:
    """Tag every line logged inside the `with` block with this request id."""
    token = request_id_var.set(request_id)
    try:
        yield
    finally:
        request_id_var.reset(token)  # back to the value before the block


class ContextFilter(logging.Filter):
    """Copies the run and request ids, and the trace id of the current span, onto every record
    a handler sees. With the trace id a log line leads to its trace in Langfuse.

    A filter on the handler, not on our loggers, so lines from other libraries get them too.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = run_id_var.get()
        record.request_id = request_id_var.get()
        record.trace_id = current_trace_id()
        return True  # a filter may also drop records; this one only adds data


def current_trace_id() -> str | None:
    """The trace id as 32 hex digits, the form Langfuse shows. None outside a span, and also
    when tracing is off: spans that record nothing have no valid id."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


class JsonFormatter(logging.Formatter):
    """One JSON object per record. severity, message and timestamp are the keys Cloud Logging
    reads from a JSON line; keys with no value are left out to keep lines short."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", None)
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "severity": record.levelname,
            "logger": record.name,
            "event": event,
            # For an event the fields are its content, so the message is just its name.
            "message": event if event is not None else record.getMessage(),
            "run_id": getattr(record, "run_id", None),
            "request_id": getattr(record, "request_id", None),
            "trace_id": getattr(record, "trace_id", None),
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # default=str: values JSON has no type for (a Path, a datetime) are written as text.
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    *, console: Console, level: int = logging.INFO, run_file: Path | None = None
) -> None:
    """Set up the root logger once per process, at the start of a command or of the app.

    console="json" writes JSON lines to stdout (the API: Cloud Run reads stdout). console="text"
    writes short readable lines to stderr (commands, whose stdout is their result). run_file
    also writes every line as JSON to that file, one file per run.
    """
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, OWNED_BY_US, False)]:
        root.removeHandler(handler)
        handler.close()

    console_handler = logging.StreamHandler(sys.stdout if console == "json" else sys.stderr)
    console_handler.setFormatter(
        JsonFormatter() if console == "json" else logging.Formatter(TEXT_FORMAT)
    )
    console_handler.setLevel(level)
    add_handler(root, console_handler)

    if run_file is not None:
        run_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(run_file, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        file_handler.setLevel(logging.INFO)  # the file keeps everything, whatever the console
        add_handler(root, file_handler)

    if console == "json":
        for name in SERVER_LOGGERS:
            server_logger = logging.getLogger(name)
            server_logger.handlers.clear()
            server_logger.propagate = True
    root.setLevel(min(level, logging.INFO))
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def add_handler(root: logging.Logger, handler: logging.Handler) -> None:
    setattr(handler, OWNED_BY_US, True)
    handler.addFilter(ContextFilter())
    root.addHandler(handler)
