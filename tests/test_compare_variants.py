"""compare_variants: reads two variants' reports and compares them question by question.

The reports here are the committed vector reports cut down to a few questions and with edited
scores, so they have a real report's shape without depending on its numbers.
"""

import json
from pathlib import Path

from evals.compare_variants import compare_variants, format_comparison, worse_questions

REPORTS = Path(__file__).parent.parent / "evals" / "reports"


def write_reports(
    tmp_path: Path, variant: str, ranks: list[int | None], correct: list[bool]
) -> None:
    retrieval = json.loads((REPORTS / "retrieval_vector_golden_v2.json").read_text())
    retrieval["questions"] = retrieval["questions"][: len(ranks)]
    for question, rank in zip(retrieval["questions"], ranks, strict=True):
        question["rank"] = rank
    (tmp_path / f"retrieval_{variant}_golden_v2.json").write_text(json.dumps(retrieval))

    answers = json.loads((REPORTS / "answers_vector_golden_v2.json").read_text())
    answerable = [q for q in answers["questions"] if q["answerable"]][: len(correct)]
    for question, passed in zip(answerable, correct, strict=True):
        question["answered"] = True
        question["error"] = None
        question["empty_answer"] = False
        question["correctness"] = {"passed": passed, "reasoning": "edited", "cost_usd": 0.0}
        question["faithfulness"] = {"passed": True, "reasoning": "edited", "cost_usd": 0.0}
    answers["questions"] = answerable
    (tmp_path / f"answers_{variant}_golden_v2.json").write_text(json.dumps(answers))


def test_every_metric_is_compared_on_the_same_questions(tmp_path: Path) -> None:
    write_reports(tmp_path, "vector", ranks=[1, 6, 2], correct=[True, False, False])
    write_reports(tmp_path, "vector_rerank", ranks=[1, 1, 1], correct=[True, True, False])

    rows = compare_variants(tmp_path, "vector", "vector_rerank", golden="golden_v2", seed=1)

    by_metric = {row.metric: row for row in rows}
    assert set(by_metric) == {"recall_at_5", "mrr", "faithfulness", "correctness"}
    recall = by_metric["recall_at_5"]
    assert (recall.pairs, recall.baseline_mean, recall.candidate_mean) == (3, 2 / 3, 1.0)
    correctness = by_metric["correctness"]
    assert (correctness.pairs, correctness.difference) == (3, 1 / 3)
    assert by_metric["faithfulness"].difference == 0.0


def test_questions_that_got_worse_are_listed(tmp_path: Path) -> None:
    write_reports(tmp_path, "vector", ranks=[1, 1], correct=[True, True])
    write_reports(tmp_path, "vector_rerank", ranks=[1, 1], correct=[False, True])

    worse = worse_questions(tmp_path, "vector", "vector_rerank", golden="golden_v2")

    first_answerable = json.loads((tmp_path / "answers_vector_golden_v2.json").read_text())
    assert worse["correctness"] == [first_answerable["questions"][0]["id"]]
    assert worse["faithfulness"] == []


def test_the_table_shows_means_difference_and_interval(tmp_path: Path) -> None:
    write_reports(tmp_path, "vector", ranks=[1, 6], correct=[True, False])
    write_reports(tmp_path, "vector_rerank", ranks=[1, 1], correct=[True, True])
    rows = compare_variants(tmp_path, "vector", "vector_rerank", golden="golden_v2", seed=1)

    table = format_comparison(rows, baseline="vector", candidate="vector_rerank")

    assert table.splitlines()[0] == (
        "| Metric | Pairs | vector | vector_rerank | Difference | 95% CI |"
    )
    assert "| correctness | 2 | 0.500 | 1.000 | +0.500 | [" in table
