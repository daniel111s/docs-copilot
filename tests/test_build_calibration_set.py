"""Choosing the calibration answers from eval reports and run logs, without a database."""

import json
from pathlib import Path

import pytest

from evals.answer_metrics import AnswerResult, Verdict
from evals.build_calibration_set import Candidate, candidates_from, choose, chunk_ids_by_case


def result(case_id: str, *, correct: bool = True, answered: bool = True) -> AnswerResult:
    verdict = Verdict(passed=correct, reasoning="r", cost_usd=0.0)
    return AnswerResult(
        id=case_id,
        category="property",
        question=f"Question {case_id}?",
        answerable=True,
        answer="Set server.port [1]." if answered else "not found",
        answered=answered,
        cited=[],
        context_has_source=True,
        faithfulness=Verdict(passed=True, reasoning="r", cost_usd=0.0) if answered else None,
        correctness=verdict if answered else None,
        answer_cost_usd=0.0,
    )


def candidate(case_id: str, variant: str, *, judge_failed: bool = False) -> Candidate:
    return Candidate(case_id, variant, "run", result(case_id, correct=not judge_failed), [1])


def test_only_answered_answers_with_their_chunks_are_candidates() -> None:
    results = [result("G01"), result("G02", answered=False), result("G03")]
    chunk_ids = {"G01": [11, 12], "G02": [13]}  # G03 has no ask.done line in the log

    found = candidates_from(results, chunk_ids, variant="vector", run_id="r1")

    assert [(c.case_id, c.chunk_ids) for c in found] == [("G01", [11, 12])]


def test_one_answer_per_question_preferring_one_the_judge_failed() -> None:
    pool = [
        candidate("G01", "vector"),
        candidate("G01", "vector_rerank", judge_failed=True),
        candidate("G02", "vector"),
        candidate("G02", "vector_rerank"),
    ]

    chosen = choose(pool, size=2, seed=1)

    assert sorted((c.case_id, c.variant) for c in chosen if c.case_id == "G01") == [
        ("G01", "vector_rerank")
    ]
    assert len({c.case_id for c in chosen}) == 2


def test_every_judge_fail_is_kept_and_the_rest_is_filled_with_passes() -> None:
    fails = [candidate(f"F{n}", "vector", judge_failed=True) for n in range(3)]
    passes = [candidate(f"P{n}", "vector") for n in range(10)]

    chosen = choose(fails + passes, size=6, seed=1)

    assert len(chosen) == 6
    assert {c.case_id for c in fails} <= {c.case_id for c in chosen}


def test_the_choice_and_its_order_depend_only_on_the_seed() -> None:
    pool = [candidate(f"G{n:02}", "vector", judge_failed=n % 4 == 0) for n in range(20)]

    first = [c.case_id for c in choose(pool, size=10, seed=3)]

    assert first == [c.case_id for c in choose(pool, size=10, seed=3)]
    # Shuffled, so the judge's fails are not grouped together when a person labels them.
    assert first != sorted(first)


def test_too_small_a_pool_is_an_error() -> None:
    with pytest.raises(ValueError, match="only 1"):
        choose([candidate("G01", "vector")], size=2, seed=1)


def test_chunk_ids_are_read_from_the_ask_done_lines_of_a_run_log(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    lines = [
        {"event": "run.start", "run_id": "r1"},
        {"event": "ask.done", "request_id": "G01", "chunk_ids": [5, 6]},
        {"event": "llm.call", "request_id": "G01"},
        {"event": "ask.done", "request_id": "G02", "chunk_ids": []},
    ]
    log.write_text("".join(json.dumps(line) + "\n" for line in lines))

    assert chunk_ids_by_case(log) == {"G01": [5, 6], "G02": []}
