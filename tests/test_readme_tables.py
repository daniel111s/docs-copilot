"""README tables built from eval reports on disk, without calling any model."""

import json
from pathlib import Path

from evals.readme_tables import (
    format_kappa_table,
    format_latency_table,
    format_variant_table,
    kappa_rows,
    variant_rows,
)


def write(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def retrieval_report(recall_at_5: float, mrr: float) -> dict[str, object]:
    return {
        "metadata": {
            "variant": "v",
            "corpus_version": "c",
            "embedding_model": "e",
            "golden_sha256": "g",
            "git_commit": "x",
            "created_at": "t",
            "retrieve_k": 50,
        },
        "overall": {
            "questions": 57,
            "recall_at_5": recall_at_5,
            "recall_at_20": 1.0,
            "recall_at_50": 1.0,
            "mrr": mrr,
        },
        "by_category": {},
        "questions": [],
    }


def answer_report(faithfulness: float, correctness: float) -> dict[str, object]:
    return {
        "metadata": {
            "variant": "v",
            "corpus_version": "c",
            "embedding_model": "e",
            "reranker_model": None,
            "retrieval_top_k": 5,
            "answer_model": "m",
            "answer_prompt_version": "answer_v1",
            "judge_model": "j",
            "judge_effort": "low",
            "rubric_version": "answer_v2",
            "rubric_sha256": "r",
            "golden_sha256": "g",
            "git_commit": "x",
            "created_at": "t",
        },
        "overall": {
            "questions": 68,
            "faithfulness": faithfulness,
            "faithfulness_questions": 48,
            "correctness": correctness,
            "correctness_questions": 55,
            "refusal": 1.0,
            "refusal_questions": 11,
            "judge_errors": 0,
        },
        "by_category": {},
        "answer_cost_usd": 0.07,
        "judge_cost_usd": 0.01,
        "questions": [],
    }


def agreement(kappa: float | None, low: float | None, high: float | None) -> dict[str, object]:
    return {
        "answers": 50,
        "judge_errors": 0,
        "kappa": kappa,
        "kappa_low": low,
        "kappa_high": high,
        "agreement": 0.9,
        "both_pass": 40,
        "both_fail": 5,
        "judge_pass_human_fail": 3,
        "judge_fail_human_pass": 2,
        "human_pass_rate": 0.86,
        "judge_pass_rate": 0.86,
    }


def calibration_report(rubric: str, judge: str, correctness_kappa: float) -> dict[str, object]:
    return {
        "metadata": {"rubric_version": rubric, "judge_model": judge},
        "faithfulness": agreement(0.6, 0.2, 0.9),
        "correctness": agreement(correctness_kappa, 0.05, 0.3),
        "judge_cost_usd": 0.02,
        "cases": [],
    }


def test_a_variant_row_joins_retrieval_and_answer_scores(tmp_path: Path) -> None:
    write(tmp_path / "retrieval_vector_golden_v2.json", retrieval_report(0.947, 0.786))
    write(tmp_path / "answers_vector_golden_v2.json", answer_report(1.0, 0.745))

    rows = variant_rows(tmp_path, variants=["vector"], golden="golden_v2")

    assert len(rows) == 1
    assert rows[0].variant == "vector"
    assert rows[0].recall_at_5 == 0.947
    assert rows[0].mrr == 0.786
    assert rows[0].faithfulness == 1.0
    assert rows[0].correctness == 0.745


def test_a_missing_report_leaves_its_columns_empty(tmp_path: Path) -> None:
    write(tmp_path / "retrieval_hybrid_golden_v2.json", retrieval_report(0.895, 0.753))

    table = format_variant_table(variant_rows(tmp_path, variants=["hybrid"], golden="golden_v2"))

    assert "| hybrid | 0.895 | 0.753 | - | - |" in table


def test_the_variant_table_keeps_the_given_order(tmp_path: Path) -> None:
    for variant in ("vector", "hybrid"):
        write(tmp_path / f"retrieval_{variant}_golden_v2.json", retrieval_report(0.9, 0.8))

    rows = variant_rows(tmp_path, variants=["vector", "hybrid"], golden="golden_v2")

    assert [row.variant for row in rows] == ["vector", "hybrid"]


def test_kappa_rows_list_every_calibration_report_with_its_interval(tmp_path: Path) -> None:
    write(
        tmp_path / "calibration_answer_v1_haiku.json",
        calibration_report("answer_v1", "anthropic/claude-haiku-5.5", 0.142),
    )
    write(
        tmp_path / "calibration_answer_v2_qwen.json",
        calibration_report("answer_v2", "qwen/qwen4-35b-a3b", 0.778),
    )

    table = format_kappa_table(kappa_rows(tmp_path))

    assert (
        "| answer_v1 | anthropic/claude-haiku-5.5 | 0.60 [0.20, 0.90] | 0.14 [0.05, 0.30] |"
        in table
    )
    assert "| answer_v2 | qwen/qwen4-35b-a3b |" in table
    assert table.index("answer_v1") < table.index("answer_v2")


def test_an_undefined_kappa_is_shown_as_a_dash(tmp_path: Path) -> None:
    report = calibration_report("answer_v2", "j", 0.5)
    report["faithfulness"] = agreement(None, None, None)
    write(tmp_path / "calibration_answer_v2_j.json", report)

    table = format_kappa_table(kappa_rows(tmp_path))

    assert "| answer_v2 | j | - | 0.50 [0.05, 0.30] |" in table


def test_the_latency_table_reads_the_probe_report(tmp_path: Path) -> None:
    write(
        tmp_path / "latency_golden_v2.json",
        {
            "metadata": {
                "url": "https://x.run.app",
                "golden": "evals/golden/golden_v2.jsonl",
                "golden_sha256": "g",
                "git_commit": "c",
                "created_at": "t",
            },
            "summary": {
                "requests": 68,
                "errors": 0,
                "first_request_ms": 6400.0,
                "warm_requests": 67,
                "p50_ms": 2100.0,
                "p95_ms": 3900.0,
                "mean_cost_usd": 0.00226,
                "total_cost_usd": 0.15,
            },
            "questions": [],
        },
    )

    table = format_latency_table(tmp_path / "latency_golden_v2.json")

    assert "| 67 | 2100 ms | 3900 ms | 6400 ms | $0.0023 |" in table
