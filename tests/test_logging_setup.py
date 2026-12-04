"""Structured logging: JSON lines, events with fields, and run and request ids from context."""

import asyncio
import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from docs_copilot.logging_setup import (
    ContextFilter,
    JsonFormatter,
    configure_logging,
    log_event,
    request_context,
)

logger = logging.getLogger("docs_copilot.test")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """configure_logging changes the root logger; put it back after each test."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def record(message: str = "plain text", **attributes: object) -> logging.LogRecord:
    made = logging.LogRecord("docs_copilot.x", logging.INFO, __file__, 1, message, None, None)
    for name, value in attributes.items():
        setattr(made, name, value)
    return made


def formatted(made: logging.LogRecord) -> dict[str, object]:
    line = JsonFormatter().format(made)
    assert "\n" not in line  # one event, one line
    parsed: dict[str, object] = json.loads(line)
    return parsed


def test_an_event_becomes_one_json_object_with_its_fields_at_the_top() -> None:
    made = record(
        "llm.call model=m",
        event="llm.call",
        fields={"model": "m", "cost_usd": 0.0002},
        run_id="run1",
        request_id="req1",
    )

    line = formatted(made)

    assert line["event"] == "llm.call"
    assert line["message"] == "llm.call"  # the fields are not repeated in the message
    assert (line["model"], line["cost_usd"]) == ("m", 0.0002)
    assert (line["run_id"], line["request_id"]) == ("run1", "req1")
    assert line["severity"] == "INFO"
    assert line["logger"] == "docs_copilot.x"
    assert str(line["timestamp"]).endswith("+00:00")


def test_a_plain_log_line_keeps_its_text_and_leaves_out_empty_keys() -> None:
    line = formatted(record("Wrote 12 pages", run_id=None, request_id=None))

    assert line["message"] == "Wrote 12 pages"
    assert "event" not in line
    assert "request_id" not in line


def test_values_json_cannot_hold_are_written_as_text() -> None:
    line = formatted(record("e", event="e", fields={"path": Path("runs/a.jsonl")}))

    assert line["path"] == "runs/a.jsonl"


def test_an_exception_is_kept_with_its_traceback() -> None:
    try:
        raise ValueError("broken")
    except ValueError:
        made = record("failed", exc_info=sys.exc_info())

    assert "ValueError: broken" in str(formatted(made)["exception"])


def test_log_event_puts_the_event_and_fields_on_the_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        log_event(logger, "rerank.call", documents=50, cost_usd=0.001)

    [made] = caplog.records
    assert made.event == "rerank.call"
    assert made.fields == {"documents": 50, "cost_usd": 0.001}
    assert made.getMessage() == "rerank.call documents=50 cost_usd=0.001"  # for text output


def test_log_event_can_log_at_another_level(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        log_event(logger, "llm.retry", level=logging.WARNING, attempt=1)

    assert caplog.records[0].levelno == logging.WARNING


def test_a_field_may_not_overwrite_a_standard_key() -> None:
    with pytest.raises(ValueError, match="message"):
        log_event(logger, "e", message="clash")


@pytest.mark.anyio
async def test_each_request_sees_only_its_own_id_even_when_they_run_together() -> None:
    seen: dict[str, str | None] = {}
    context = ContextFilter()

    async def handle(request_id: str) -> None:
        with request_context(request_id):
            await asyncio.sleep(0)  # let the other request run in between
            made = record()
            context.filter(made)
            seen[request_id] = made.request_id

    await asyncio.gather(handle("a"), handle("b"))

    assert seen == {"a": "a", "b": "b"}
    made = record()
    context.filter(made)
    assert made.request_id is None  # reset when the block ends


def test_json_console_writes_one_object_per_line_to_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(console="json")

    with request_context("req9"):
        log_event(logger, "ask.done", answered=True)

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (line["event"], line["answered"], line["request_id"]) == ("ask.done", True, "req9")


def test_text_console_writes_readable_lines_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(console="text")

    log_event(logger, "embedding.call", texts=3)

    captured = capsys.readouterr()
    assert captured.out == ""  # stdout stays free for the command's own output
    assert "INFO embedding.call texts=3" in captured.err


def test_configuring_twice_does_not_print_every_line_twice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(console="json")
    configure_logging(console="json")

    log_event(logger, "e")

    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_chatty_libraries_log_only_warnings() -> None:
    configure_logging(console="json")

    assert logging.getLogger("httpx").level == logging.WARNING  # it logs every request URL
    assert logging.getLogger("anthropic").level == logging.WARNING


def test_with_json_output_uvicorn_lines_go_through_the_json_handler() -> None:
    access = logging.getLogger("uvicorn.access")
    access.addHandler(logging.StreamHandler())  # what uvicorn sets up before the app starts
    access.propagate = False

    configure_logging(console="json")

    assert access.handlers == []
    assert access.propagate is True
