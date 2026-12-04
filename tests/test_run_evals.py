"""The retrieval eval runner with a fake retriever: no database, no embedding API."""

import json
import logging
from pathlib import Path

import pytest

from docs_copilot.retrieval.vector import RetrievedChunk
from evals.golden_set import GoldenCase
from evals.retrieval_metrics import ReportMetadata, RetrievalReport
from evals.run_evals import (
    VARIANTS,
    build_report,
    evaluate_retrieval,
    format_summary,
    main,
    report_path,
    write_report,
)

URL = "https://docs.spring.io/spring-boot/3.5/reference/"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def case(
    case_id: str, question: str, page: str, category: str = "property", **labels: object
) -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": case_id,
            "question": question,
            "expected_answer": "Fixture answer.",
            "expected_sources": [{"page": page, "heading": "B"}],
            "category": category,
            "answerable": True,
            **labels,
        }
    )


UNANSWERABLE = GoldenCase.model_validate(
    {
        "id": "t009",
        "question": "Not in the docs?",
        "expected_answer": "Not covered.",
        "expected_sources": [],
        "category": "not_in_docs",
        "answerable": False,
    }
)

CASES = [
    case("t001", "found first?", "web/a.html"),
    case("t002", "not found?", "web/missing.html", category="concept"),
    UNANSWERABLE,
]


def chunk(page: str) -> RetrievedChunk:
    return RetrievedChunk(1, page, URL + page, ("Page", "B", "Deeper"), "Text.", 0.5)


class FakeRetriever:
    """Returns the same chunks for every question and remembers what it was asked."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    async def __call__(self, question: str) -> list[RetrievedChunk]:
        self.questions.append(question)
        return [chunk("web/a.html"), chunk("web/other.html")]


METADATA = ReportMetadata(
    variant="vector",
    corpus_version="v3.5.16",
    embedding_model="voyage-4-lite",
    golden_sha256="abc",
    git_commit="def",
    created_at="2026-11-30T12:00:00+00:00",
    retrieve_k=10,
)


@pytest.mark.anyio
async def test_only_answerable_cases_are_retrieved_in_golden_order() -> None:
    retrieve = FakeRetriever()

    results = await evaluate_retrieval(CASES, retrieve)

    assert retrieve.questions == ["found first?", "not found?"]
    assert [(r.id, r.rank) for r in results] == [("t001", 1), ("t002", None)]
    # What was retrieved is kept per question, to explain a miss without running it again.
    assert results[1].retrieved == ["web/a.html > B > Deeper", "web/other.html > B > Deeper"]


@pytest.mark.anyio
async def test_report_has_overall_and_per_category_scores() -> None:
    report = build_report(METADATA, await evaluate_retrieval(CASES, FakeRetriever()))

    assert report.overall.questions == 2
    assert report.overall.recall_at_5 == 0.5
    assert report.by_category["property"].mrr == 1.0
    assert report.by_category["concept"].mrr == 0.0


LABELLED = [
    case("t001", "found?", "web/a.html", style="symptom", messy=True, author="gemini"),
    case("t002", "missed?", "web/missing.html", style="symptom", messy=False, author="claude"),
    case("t003", "also found?", "web/a.html", style="task", messy=False, author="gemini"),
]


@pytest.mark.anyio
async def test_report_has_scores_per_style_messiness_and_author() -> None:
    report = build_report(METADATA, await evaluate_retrieval(LABELLED, FakeRetriever()))

    assert report.by_style["symptom"].recall_at_5 == 0.5
    assert report.by_style["task"].recall_at_5 == 1.0
    assert report.by_messy["messy"].questions == 1
    assert report.by_messy["clean"].questions == 2
    assert report.by_author["gemini"].recall_at_5 == 1.0
    assert report.by_author["claude"].recall_at_5 == 0.0


@pytest.mark.anyio
async def test_cases_without_labels_have_no_label_groups() -> None:
    # The v1 golden set has no labels; its report must not show an empty "None" group.
    report = build_report(METADATA, await evaluate_retrieval(CASES, FakeRetriever()))

    assert (report.by_style, report.by_messy, report.by_author) == ({}, {}, {})


@pytest.mark.parametrize(
    ("golden", "expected"),
    [
        ("evals/golden/golden.jsonl", "evals/reports/retrieval_vector.json"),
        ("evals/golden/golden_v2.jsonl", "evals/reports/retrieval_vector_golden_v2.json"),
    ],
)
def test_report_name_depends_on_the_golden_set(golden: str, expected: str) -> None:
    # v1 keeps its old name, so its report can still be compared with the one on main.
    assert report_path("vector", Path(golden)) == Path(expected)


@pytest.mark.anyio
async def test_summary_shows_label_groups() -> None:
    report = build_report(METADATA, await evaluate_retrieval(LABELLED, FakeRetriever()))

    summary = format_summary(report)

    assert "By style:" in summary and "symptom" in summary
    assert "By author:" in summary and "claude" in summary


@pytest.mark.anyio
async def test_report_is_written_as_json_and_reads_back(tmp_path: Path) -> None:
    report = build_report(METADATA, await evaluate_retrieval(CASES, FakeRetriever()))
    path = tmp_path / "reports" / "retrieval_vector.json"

    write_report(path, report)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["metadata"]["variant"] == "vector"
    assert saved["questions"][0]["recall_at_5"] == 1.0  # derived values are saved too
    assert RetrievalReport.model_validate_json(path.read_text(encoding="utf-8")) == report


class LongRetriever:
    """Returns 50 chunks with the expected one at position 30."""

    async def __call__(self, question: str) -> list[RetrievedChunk]:
        chunks = [chunk(f"web/other{n}.html") for n in range(50)]
        chunks[29] = chunk("web/a.html")
        return chunks


@pytest.mark.anyio
async def test_rank_counts_all_retrieved_chunks_but_only_the_top_10_are_kept() -> None:
    [result] = await evaluate_retrieval(CASES[:1], LongRetriever())

    assert result.rank == 30
    assert len(result.retrieved) == 10  # keeps the report readable


@pytest.mark.anyio
async def test_summary_shows_the_candidate_recall_and_what_no_reranker_can_reach() -> None:
    report = build_report(METADATA, await evaluate_retrieval(CASES, FakeRetriever()))

    summary = format_summary(report)

    assert "recall@20 0.500" in summary and "recall@50 0.500" in summary
    # t002's source is in none of the retrieved chunks.
    assert "t002" in summary.split("Not in the top 50")[1]


@pytest.mark.anyio
async def test_summary_lists_the_questions_missed_in_the_top_5() -> None:
    report = build_report(METADATA, await evaluate_retrieval(CASES, FakeRetriever()))

    summary = format_summary(report)

    assert "recall@5 0.500" in summary
    assert "t002" in summary and "not found?" in summary
    assert "t001" not in summary.split("Missed")[1]


def test_every_retrieval_variant_can_be_evaluated() -> None:
    assert VARIANTS == ("vector", "hybrid", "vector_rerank", "hybrid_rerank")


def test_an_unknown_variant_stops_before_any_retrieval(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--variant", "bm25"])
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.anyio
async def test_each_case_logs_its_rank(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        await evaluate_retrieval(CASES, FakeRetriever())

    events = [r for r in caplog.records if getattr(r, "event", None) == "eval.case"]
    assert [r.fields for r in events] == [  # type: ignore[attr-defined]
        {"case_id": "t001", "rank": 1},
        {"case_id": "t002", "rank": None},
    ]
