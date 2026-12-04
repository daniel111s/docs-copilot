"""Build the frozen calibration set from eval reports: uv run python -m evals.build_calibration_set

Free: reads committed reports, their run logs (runs/*_<run_id>.jsonl, for the chunk ids each
answer was given) and the chunk texts from the local database. No model is called.

Choice, fixed by a seed:
- answered answers only (a "not found" answer has nothing to grade), one per golden question,
  so no question is graded twice;
- for a question answered in several reports, an answer the judge failed is preferred, because
  fails are rare and kappa needs both classes;
- every question with a judge fail is kept, the rest is filled at random;
- the final order is shuffled, so the labeller does not see the judge's fails grouped.
"""

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg

from docs_copilot.config import get_settings
from docs_copilot.generation.citations import parse_answer
from evals.answer_metrics import AnswerReport, AnswerResult
from evals.calibration_set import ANSWERS_FILE, CalibrationCase, Source, write_jsonl
from evals.golden_set import load_golden
from evals.run_answer_evals import DEFAULT_GOLDEN

DEFAULT_REPORTS = (
    Path("evals/reports/answers_vector_golden_v2.json"),
    Path("evals/reports/answers_vector_rerank_golden_v2.json"),
)
CALIBRATION_SIZE = 50  # SCOPE.md: 50 answers labelled by hand
SEED = 17

CHUNKS_SQL = """
    SELECT id, source_path, source_url, heading_path, content
    FROM chunks
    WHERE id = ANY(%(ids)s)
"""


@dataclass(frozen=True)
class Candidate:
    case_id: str
    variant: str
    run_id: str
    result: AnswerResult
    chunk_ids: list[int]  # the sources in prompt order: chunk_ids[0] is [1]

    @property
    def judge_failed(self) -> bool:
        verdicts = (self.result.faithfulness, self.result.correctness)
        return any(verdict is not None and verdict.passed is False for verdict in verdicts)


def chunk_ids_by_case(run_log: Path) -> dict[str, list[int]]:
    """The chunks each case's answer was given, from the ask.done lines of its run log."""
    found: dict[str, list[int]] = {}
    for line in run_log.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "ask.done" and event.get("request_id"):
            found[event["request_id"]] = [int(chunk_id) for chunk_id in event["chunk_ids"]]
    return found


def candidates_from(
    results: Sequence[AnswerResult],
    chunk_ids: dict[str, list[int]],
    *,
    variant: str,
    run_id: str,
) -> list[Candidate]:
    return [
        Candidate(result.id, variant, run_id, result, chunk_ids[result.id])
        for result in results
        if result.answered and result.error is None and result.id in chunk_ids
    ]


def choose(pool: Sequence[Candidate], *, size: int, seed: int) -> list[Candidate]:
    rng = random.Random(seed)
    by_case: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in pool:
        by_case[candidate.case_id].append(candidate)
    if len(by_case) < size:
        raise ValueError(f"only {len(by_case)} questions with an answer, {size} needed")

    one_per_case = []
    for case_id in sorted(by_case):
        options = by_case[case_id]
        failed = [option for option in options if option.judge_failed]
        one_per_case.append(rng.choice(failed or options))

    fails = [candidate for candidate in one_per_case if candidate.judge_failed]
    passes = [candidate for candidate in one_per_case if not candidate.judge_failed]
    chosen = fails[:size] + rng.sample(passes, max(size - len(fails), 0))
    rng.shuffle(chosen)
    return chosen


def load_sources(connection: psycopg.Connection, chunk_ids: list[int]) -> list[Source]:
    rows = connection.execute(CHUNKS_SQL, {"ids": chunk_ids}).fetchall()
    by_id = {row[0]: row for row in rows}
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in by_id]
    if missing:
        raise ValueError(f"chunks {missing} are not in the database: was the corpus re-ingested?")
    return [
        Source(
            number=number,
            chunk_id=chunk_id,
            source_path=by_id[chunk_id][1],
            source_url=by_id[chunk_id][2],
            heading_path=tuple(by_id[chunk_id][3]),
            content=by_id[chunk_id][4],
        )
        for number, chunk_id in enumerate(chunk_ids, start=1)
    ]


def run_log_of(run_id: str, runs_dir: Path) -> Path:
    [path] = runs_dir.glob(f"*_{run_id}.jsonl")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the judge calibration set.")
    parser.add_argument("--reports", type=Path, nargs="+", default=list(DEFAULT_REPORTS))
    parser.add_argument("--out", type=Path, default=ANSWERS_FILE)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists and is frozen; write a new version instead")

    settings = get_settings()
    references = {case.id: case.expected_answer for case in load_golden(DEFAULT_GOLDEN)}
    pool: list[Candidate] = []
    for path in args.reports:
        report = AnswerReport.model_validate_json(path.read_text(encoding="utf-8"))
        run_id = report.metadata.run_id
        if run_id is None:
            raise SystemExit(f"{path} has no run_id, so its chunks cannot be found")
        chunk_ids = chunk_ids_by_case(run_log_of(run_id, settings.runs_dir))
        pool += candidates_from(
            report.questions, chunk_ids, variant=report.metadata.variant, run_id=run_id
        )

    chosen = choose(pool, size=CALIBRATION_SIZE, seed=SEED)
    with psycopg.connect(settings.database_url) as connection:
        cases = [
            calibration_case(
                number,
                candidate,
                load_sources(connection, candidate.chunk_ids),
                references[candidate.case_id],
            )
            for number, candidate in enumerate(chosen, start=1)
        ]
    write_jsonl(args.out, list(cases))
    fails = sum(candidate.judge_failed for candidate in chosen)
    print(f"Wrote {len(cases)} answers to {args.out} ({fails} failed by the judge).")
    return 0


def calibration_case(
    number: int, candidate: Candidate, sources: list[Source], reference_answer: str
) -> CalibrationCase:
    chunks = [source.as_chunk() for source in sources]
    # The same parser the service uses, so cited numbers match what the user would see.
    citations = parse_answer(candidate.result.answer, chunks).citations
    return CalibrationCase(
        id=f"K{number:02}",
        case_id=candidate.case_id,
        variant=candidate.variant,
        run_id=candidate.run_id,
        category=candidate.result.category.value,
        question=candidate.result.question,
        reference_answer=reference_answer,
        answer=candidate.result.answer,
        cited=[citation.number for citation in citations],
        sources=sources,
    )


if __name__ == "__main__":
    raise SystemExit(main())
