"""A logged run: one JSONL file per command run, opened by run.start and closed by run.end."""

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.logging_setup import log_event
from docs_copilot.run_context import git_state, logged_run, settings_snapshot

logger = logging.getLogger("docs_copilot.test")


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://user:db-password@localhost:5432/x",
        openrouter_api_key=SecretStr("sk-or-secret"),
        voyage_api_key=SecretStr("pa-secret"),
        runs_dir=tmp_path / "runs",
    )


def lines_of(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_snapshot_keeps_what_shapes_a_result_and_no_secret(tmp_path: Path) -> None:
    snapshot = settings_snapshot(settings(tmp_path))

    assert snapshot["llm_model"] == "google/gemini-3.5-flash-lite"
    assert snapshot["retrieval_variant"] == "vector"
    assert snapshot["answer_prompt_version"] == "answer_broken_demo"
    assert re.fullmatch(r"[0-9a-f]{64}", str(snapshot["answer_prompt_sha256"]))
    text = json.dumps(snapshot, default=str)
    for secret in ("sk-or-secret", "pa-secret", "db-password"):
        assert secret not in text
    assert "database_url" not in snapshot  # a plain string with the password in it


def test_git_state_names_the_commit_and_whether_files_changed() -> None:
    state = git_state()

    assert re.fullmatch(r"[0-9a-f]{40}", str(state["git_commit"]))
    assert isinstance(state["git_dirty"], bool)


def test_a_run_writes_its_events_to_one_jsonl_file(tmp_path: Path) -> None:
    with logged_run("answer-evals", settings(tmp_path), variant="vector") as run:
        log_event(logger, "eval.case", case_id="G01")

    [path] = (tmp_path / "runs").glob("*.jsonl")
    assert path == run.file
    assert re.fullmatch(r"\d{8}T\d{6}Z_answer-evals_[0-9a-f]{12}\.jsonl", path.name)
    events = lines_of(path)
    assert [line["event"] for line in events] == ["run.start", "eval.case", "run.end"]
    assert {line["run_id"] for line in events} == {run.run_id}
    start, end = events[0], events[-1]
    assert (start["schema"], start["command"], start["variant"]) == (1, "answer-evals", "vector")
    assert "settings" in start and "git_commit" in start
    assert end["status"] == "ok"
    assert isinstance(end["duration_s"], float)


def test_a_failed_run_ends_with_status_error_and_the_traceback(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), logged_run("ingest", settings(tmp_path)):
        raise RuntimeError("database gone")

    [path] = (tmp_path / "runs").glob("*.jsonl")
    events = lines_of(path)
    failed = next(line for line in events if line.get("event") == "run.failed")
    assert "RuntimeError: database gone" in str(failed["exception"])
    assert events[-1]["event"] == "run.end"
    assert events[-1]["status"] == "error"
