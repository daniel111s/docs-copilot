"""The eval gate: thresholds, questions that got worse against main, and the summary."""

import json
from pathlib import Path

from evals.check_thresholds import (
    Gate,
    check_metrics,
    load_gate,
    main,
    worse_answers,
    worse_retrieval,
)

THRESHOLDS = Path("evals/thresholds.yaml")


def test_the_committed_thresholds_load() -> None:
    gate = load_gate(THRESHOLDS)

    assert gate.retrieval.min == {"recall_at_5": 0.92, "mrr": 0.75}
    assert gate.answers.min["refusal"] == 1.0
    assert gate.answers.max == {"empty_answers": 2}


def test_metrics_below_a_minimum_or_above_a_maximum_fail() -> None:
    checks = check_metrics(
        {"correctness": 0.70, "refusal": 0.909, "empty_answers": 3, "faithfulness": None},
        minimum={"correctness": 0.68, "refusal": 1.0, "faithfulness": 0.93},
        maximum={"empty_answers": 2},
    )

    assert [(c.metric, c.passed) for c in checks] == [
        ("correctness", True),
        ("refusal", False),
        ("faithfulness", False),  # a missing value cannot pass
        ("empty_answers", False),
    ]


def retrieval_report(ranks: dict[str, int | None], recall: float = 0.95) -> dict[str, object]:
    return {
        "overall": {"recall_at_5": recall, "mrr": 0.8},
        "questions": [{"id": case_id, "rank": rank} for case_id, rank in ranks.items()],
    }


def test_retrieval_questions_whose_rank_got_worse_are_listed() -> None:
    base = retrieval_report({"G01": 1, "G02": 3, "G03": None, "G04": 2})
    head = retrieval_report({"G01": 4, "G02": 3, "G03": 1, "G04": None})

    assert worse_retrieval(base, head) == ["G01 rank 1 -> 4", "G04 rank 2 -> not found"]


def answer_question(case_id: str, correctness: float | None) -> dict[str, object]:
    return {
        "id": case_id,
        "faithfulness_score": 1.0,
        "correctness_score": correctness,
        "refusal_score": None,
    }


def test_answer_scores_that_went_from_pass_to_fail_are_listed() -> None:
    base = {"questions": [answer_question("G01", 1.0), answer_question("G02", 0.0)]}
    head = {"questions": [answer_question("G01", 0.0), answer_question("G02", 1.0)]}

    assert worse_answers(base, head) == ["G01 correctness 1 -> 0"]


def write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data))
    return path


def gate_file(tmp_path: Path) -> Path:
    retrieval = write(tmp_path / "retrieval.json", retrieval_report({"G01": 1}))
    answers = write(
        tmp_path / "answers.json",
        {
            "overall": {
                "faithfulness": 0.97,
                "correctness": 0.60,
                "refusal": 1.0,
                "empty_answers": 0,
            },
            "questions": [answer_question("G01", 0.0)],
        },
    )
    path = tmp_path / "thresholds.yaml"
    path.write_text(
        f"retrieval:\n  report: {retrieval}\n  min:\n    recall_at_5: 0.92\n"
        f"answers:\n  report: {answers}\n  min:\n    correctness: 0.68\n"
        f"  max:\n    empty_answers: 2\n"
    )
    return path


def test_the_gate_fails_writes_a_summary_and_lists_regressions(tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    baselines = {
        "retrieval": retrieval_report({"G01": 1}),
        "answers": {"questions": [answer_question("G01", 1.0)]},
    }

    code = main(
        ["--thresholds", str(gate_file(tmp_path)), "--summary", str(summary)],
        load_baseline=lambda kind, path: baselines[kind],
    )

    text = summary.read_text()
    assert code == 1
    assert "| answers | correctness | 0.600 | >= 0.680 | fail |" in text
    assert "G01 correctness 1 -> 0" in text


def test_without_a_baseline_the_gate_still_checks_thresholds(tmp_path: Path) -> None:
    code = main(
        ["--thresholds", str(gate_file(tmp_path))],
        load_baseline=lambda kind, path: None,
    )

    assert code == 1


def test_gate_model_rejects_unknown_sections() -> None:
    try:
        Gate.model_validate(
            {
                "retrieval": {"report": "x", "min": {}},
                "answers": {"report": "y", "min": {}},
                "extra": {},
            }
        )
    except ValueError:
        return
    raise AssertionError("an unknown section was accepted")
