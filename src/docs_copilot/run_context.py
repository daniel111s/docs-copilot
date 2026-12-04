"""A logged run of a command: a run id, one JSONL file and what is needed to reproduce it.

    with logged_run("answer-evals", settings, variant="vector") as run:
        ...  # every line logged here carries run.run_id and goes to run.file

The file (runs/<UTC time>_<command>_<run id>.jsonl, not committed) starts with a run.start
event and ends with run.end. run.start holds what the result depends on: git commit, whether
files had uncommitted changes, the command line, and the settings that shape a result. Secrets
and the database URL (which contains its password) are never in it: the snapshot lists the
settings to keep, instead of dumping all and leaving some out.
"""

import hashlib
import logging
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docs_copilot.config import Settings
from docs_copilot.logging_setup import configure_logging, log_event, log_fields, run_id_var

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1  # of the event fields; raised when a field changes meaning or is renamed

# Settings that change a result. Anything not listed here is not logged.
LOGGED_SETTINGS = (
    "spring_boot_version",
    "chunk_min_tokens",
    "chunk_max_tokens",
    "chunk_overlap_ratio",
    "embedding_model",
    "embedding_dimensions",
    "retrieval_variant",
    "retrieval_top_k",
    "reranker_model",
    "llm_provider",
    "llm_model",
    "llm_routing_provider",
    "llm_reasoning_effort",
    "llm_max_output_tokens",
    "answer_prompt_version",
    "judge_provider",
    "judge_model",
    "judge_routing_provider",
    "judge_effort",
    "judge_max_output_tokens",
)


@dataclass(frozen=True)
class Run:
    run_id: str
    file: Path


@contextmanager
def logged_run(command: str, settings: Settings, **fields: object) -> Iterator[Run]:
    """Set up logging for one command run; extra fields go into run.start (variant, golden)."""
    run_id = uuid.uuid4().hex[:12]
    started_at = datetime.now(UTC)
    run = Run(run_id, settings.runs_dir / f"{started_at:%Y%m%dT%H%M%SZ}_{command}_{run_id}.jsonl")
    configure_logging(console="text", run_file=run.file)
    token = run_id_var.set(run_id)
    started = time.perf_counter()
    start: dict[str, object] = {"schema": SCHEMA_VERSION, "command": command, "argv": sys.argv[1:]}
    start |= git_state()
    start["settings"] = settings_snapshot(settings)
    log_fields(logger, "run.start", start | fields)
    status = "error"
    try:
        yield run
        status = "ok"
    except BaseException:
        logger.exception("run failed", extra={"event": "run.failed"})
        raise
    finally:
        duration_s = round(time.perf_counter() - started, 3)
        log_event(logger, "run.end", status=status, duration_s=duration_s, run_file=run.file)
        run_id_var.reset(token)


def settings_snapshot(settings: Settings) -> dict[str, object]:
    snapshot: dict[str, object] = {name: getattr(settings, name) for name in LOGGED_SETTINGS}
    prompt = settings.prompts_dir / f"{settings.answer_prompt_version}.txt"
    snapshot["answer_prompt_sha256"] = sha256_of(prompt)
    snapshot["corpus_manifest_sha256"] = sha256_of(settings.corpus_dir / "manifest.json")
    return snapshot


def sha256_of(path: Path) -> str | None:
    """The file's checksum, or None when it is not there (no corpus downloaded, for example)."""
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict[str, object]:
    """The checked-out commit and whether tracked files have uncommitted changes.

    None for both outside a git checkout, e.g. in the container image.
    """
    try:
        commit = run_git("rev-parse", "HEAD")
        changes = run_git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": bool(changes)}


def run_git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
