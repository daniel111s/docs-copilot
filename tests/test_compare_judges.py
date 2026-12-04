"""The judge comparison table, built from calibration reports without calling any model."""

from pathlib import Path

from evals.calibrate import CalibrationReport, Consistency, MetricAgreement
from evals.compare_judges import JudgeRow, format_table, meets_criterion, rows_from

FAITHFULNESS = MetricAgreement(
    answers=50,
    judge_errors=0,
    kappa=0.6,
    kappa_low=0.0,
    kappa_high=1.0,
    agreement=0.96,
    both_pass=46,
    both_fail=2,
    judge_pass_human_fail=0,
    judge_fail_human_pass=2,
    human_pass_rate=0.96,
    judge_pass_rate=0.92,
)


def report(
    model: str, *, kappa: float, cost: float, same: float = 0.95, errors: int = 0
) -> CalibrationReport:
    correctness = FAITHFULNESS.model_copy(
        update={
            "kappa": kappa,
            "kappa_low": kappa - 0.3,
            "kappa_high": kappa + 0.2,
            "judge_errors": errors,
        }
    )
    return CalibrationReport(
        metadata={"judge_model": model, "rubric_version": "answer_v2", "repeats": 2},
        faithfulness=FAITHFULNESS,
        correctness=correctness,
        faithfulness_consistency=Consistency(answers=50, same_verdict=0.96, kappa=0.7),
        correctness_consistency=Consistency(answers=50, same_verdict=same, kappa=0.8),
        judge_cost_usd=cost,
        cases=[],
    )


def write(tmp_path: Path, name: str, made: CalibrationReport) -> None:
    (tmp_path / name).write_text(made.model_dump_json())


def test_rows_are_read_from_the_reports_of_one_rubric_cheapest_first(tmp_path: Path) -> None:
    write(tmp_path, "calibration_answer_v2_a.json", report("a/strong", kappa=0.7, cost=1.6))
    write(tmp_path, "calibration_answer_v2_b.json", report("b/cheap", kappa=0.62, cost=0.02))
    write(tmp_path, "calibration_answer_v1_c.json", report("c/old", kappa=0.1, cost=0.01))

    rows = rows_from(tmp_path, rubric_version="answer_v2")

    assert [row.model for row in rows] == ["b/cheap", "a/strong"]
    assert rows[0].cost_per_pass == 0.01  # two repeats in the report


def test_the_criterion_needs_kappa_few_errors_and_consistency() -> None:
    good = JudgeRow.of(report("m", kappa=0.61, cost=0.1))

    assert meets_criterion(good)
    assert not meets_criterion(JudgeRow.of(report("m", kappa=0.55, cost=0.1)))
    assert not meets_criterion(JudgeRow.of(report("m", kappa=0.7, cost=0.1, errors=3)))
    assert not meets_criterion(JudgeRow.of(report("m", kappa=0.7, cost=0.1, same=0.85)))


def test_table_names_the_cheapest_judge_that_meets_the_criterion() -> None:
    rows = [
        JudgeRow.of(report("b/cheap", kappa=0.5, cost=0.02)),
        JudgeRow.of(report("c/mid", kappa=0.65, cost=0.1)),
        JudgeRow.of(report("a/strong", kappa=0.75, cost=1.6)),
    ]

    table = format_table(rows)

    assert "| c/mid | 0.650 [0.350, 0.850] |" in table
    assert "Chosen: c/mid" in table
