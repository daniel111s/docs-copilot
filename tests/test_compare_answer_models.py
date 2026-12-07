"""The answer model comparison table, from answer eval reports, without calling any model."""

from pathlib import Path

import pytest

from evals.answer_metrics import AnswerReport, AnswerReportMetadata, AnswerScores
from evals.compare_answer_models import ModelRow, format_table, meets_criterion, rows_from


def report(
    model: str,
    *,
    correctness: float,
    faithfulness: float = 0.98,
    refusal: float = 1.0,
    cost: float = 0.068,
    p95: float = 2000,
) -> AnswerReport:
    scores = AnswerScores(
        questions=68,
        faithfulness=faithfulness,
        faithfulness_questions=47,
        correctness=correctness,
        correctness_questions=57,
        answered_correctness=0.85,
        answered_correctness_questions=47,
        refused_answerable=10,
        refusal=refusal,
        refusal_questions=11,
        judge_errors=0,
    )
    metadata = AnswerReportMetadata(
        variant="vector",
        corpus_version="v",
        embedding_model="e",
        reranker_model=None,
        retrieval_top_k=5,
        answer_model=model,
        answer_prompt_version="answer_v1",
        judge_model="qwen/qwen4-35b-a3b",
        judge_effort="low",
        rubric_version="answer_v2",
        rubric_sha256="r",
        golden_sha256="g",
        git_commit="c",
        created_at="t",
    )
    return AnswerReport(
        metadata=metadata,
        overall=scores,
        by_category={},
        answer_cost_usd=cost,
        judge_cost_usd=0.015,
        latency_p50_ms=1000,
        latency_p95_ms=p95,
        questions=[],
    )


def test_rows_come_from_the_variant_reports_cheapest_first(tmp_path: Path) -> None:
    (tmp_path / "answers_vector_golden_v2.json").write_text(
        report("google/gemini", correctness=0.70).model_dump_json()
    )
    (tmp_path / "answers_vector_golden_v2_deepseek.json").write_text(
        report("deepseek/flash", correctness=0.68, cost=0.0068).model_dump_json()
    )
    (tmp_path / "answers_vector_rerank_golden_v2.json").write_text(
        report("google/gemini", correctness=0.82).model_dump_json()
    )

    rows = rows_from(tmp_path, variant="vector", golden="golden_v2")

    assert [row.model for row in rows] == ["deepseek/flash", "google/gemini"]
    assert rows[0].cost_per_question == pytest.approx(0.0001)


def test_the_criterion_guards_refusal_faithfulness_correctness_and_latency() -> None:
    assert meets_criterion(ModelRow.of(report("m", correctness=0.67)))
    assert not meets_criterion(ModelRow.of(report("m", correctness=0.66)))
    assert not meets_criterion(ModelRow.of(report("m", correctness=0.8, refusal=10 / 11)))
    assert not meets_criterion(ModelRow.of(report("m", correctness=0.8, faithfulness=0.94)))
    assert not meets_criterion(ModelRow.of(report("m", correctness=0.8, p95=4500)))


def test_table_names_the_cheapest_model_that_meets_the_criterion() -> None:
    rows = [
        ModelRow.of(report("cheap/bad", correctness=0.5, cost=0.003)),
        ModelRow.of(report("mid/ok", correctness=0.7, cost=0.01)),
        ModelRow.of(report("google/gemini", correctness=0.7, cost=0.07)),
    ]

    table = format_table(rows)

    assert "| mid/ok | 0.700 |" in table
    assert "Chosen: mid/ok" in table
