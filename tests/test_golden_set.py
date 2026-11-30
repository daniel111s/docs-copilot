"""Golden set format and checks. The cases here are made-up test fixtures, not golden examples."""

import json
from pathlib import Path

import pytest

from docs_copilot.ingest.download import MANIFEST_FILE, sha256_of
from docs_copilot.retrieval.vector import RetrievedChunk
from evals import check_golden
from evals.golden_set import (
    Author,
    Category,
    ExpectedSource,
    GoldenCase,
    GoldenSetError,
    Style,
    check_against_chunks,
    check_sources,
    load_golden,
)

VERSION = "v3.5.16"
REFERENCE = "https://docs.spring.io/spring-boot/3.5/reference/"


def case(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "id": "t001",
        "question": "Fixture question about section B?",
        "expected_answer": "Fixture answer.",
        "expected_sources": [{"page": "web/a.html", "heading": "Section B"}],
        "category": "property",
        "answerable": True,
    }
    values.update(overrides)
    return values


def write_golden(path: Path, cases: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return path


# Format


def test_valid_file_is_loaded_in_order(tmp_path: Path) -> None:
    unanswerable = case(
        id="t002",
        expected_sources=[],
        category="not_in_docs",
        answerable=False,
    )
    path = write_golden(tmp_path / "golden.jsonl", [case(), unanswerable])

    cases = load_golden(path)

    assert [c.id for c in cases] == ["t001", "t002"]
    assert cases[0].expected_sources == [ExpectedSource(page="web/a.html", heading="Section B")]
    assert cases[0].category is Category.PROPERTY
    assert not cases[1].answerable


def test_v2_labels_are_loaded_and_optional(tmp_path: Path) -> None:
    labelled = case(
        id="t002",
        style="symptom",
        messy=True,
        author="gemini_edited",
        original_question="Fixture question as first written?",
    )
    path = write_golden(tmp_path / "golden.jsonl", [case(), labelled])

    plain, v2 = load_golden(path)

    # A v1 case has no labels, so golden.jsonl still loads unchanged.
    assert (plain.style, plain.messy, plain.author, plain.original_question) == (None,) * 4
    assert v2.style is Style.SYMPTOM
    assert v2.messy is True
    assert v2.author is Author.GEMINI_EDITED
    assert v2.original_question == "Fixture question as first written?"


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n" + json.dumps(case()) + "\n\n", encoding="utf-8")

    assert len(load_golden(path)) == 1


@pytest.mark.parametrize(
    ("bad_case", "message"),
    [
        (case(question="   "), "question"),
        (case(category="opinion"), "category"),
        (case(extra_field=1), "extra_field"),
        (case(expected_sources=[]), "expected_sources"),  # answerable needs a source
        (case(answerable=False, category="not_in_docs"), "expected_sources"),
        (case(answerable=False, expected_sources=[]), "not_in_docs"),  # category must match
        (case(expected_sources=[{"page": "web/a.html"}]), "heading"),
        (case(style="riddle"), "style"),
        (case(author="human"), "author"),
    ],
)
def test_invalid_case_is_reported_with_its_line_number(
    tmp_path: Path, bad_case: dict[str, object], message: str
) -> None:
    path = write_golden(tmp_path / "golden.jsonl", [case(id="t000"), bad_case])

    with pytest.raises(GoldenSetError) as raised:
        load_golden(path)

    [problem] = raised.value.problems
    assert problem.startswith("line 2:")
    assert message in problem


def test_duplicate_ids_are_reported(tmp_path: Path) -> None:
    path = write_golden(tmp_path / "golden.jsonl", [case(), case()])

    with pytest.raises(GoldenSetError, match="t001"):
        load_golden(path)


def test_line_that_is_not_json_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text(json.dumps(case()) + "\n{not json\n", encoding="utf-8")

    with pytest.raises(GoldenSetError) as raised:
        load_golden(path)

    assert raised.value.problems[0].startswith("line 2:")


def test_all_problems_are_reported_at_once(tmp_path: Path) -> None:
    path = write_golden(tmp_path / "golden.jsonl", [case(question=""), case(category="x")])

    with pytest.raises(GoldenSetError) as raised:
        load_golden(path)

    assert len(raised.value.problems) == 2


# Sources against the downloaded corpus


def page_html(title: str, headings: list[str]) -> str:
    body = "".join(
        f'<div class="sect1"><h2>{heading}</h2><div class="paragraph"><p>Text.</p></div></div>'
        for heading in headings
    )
    return f'<html><article class="doc"><h1 class="page">{title}</h1>{body}</article></html>'


def write_corpus(directory: Path) -> Path:
    pages = {"web/a.html": page_html("Page A", ["Section B", "The “Quoted” Section"])}
    entries = []
    for path, html in pages.items():
        file = directory / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(html, encoding="utf-8")
        entries.append({"url": REFERENCE + path, "path": path, "sha256": sha256_of(html)})
    manifest = {"spring_boot_version": VERSION, "downloaded_at": "2026-11-30", "pages": entries}
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def golden_case(*sources: tuple[str, str]) -> GoldenCase:
    expected = [{"page": page, "heading": heading} for page, heading in sources]
    return GoldenCase.model_validate(case(expected_sources=expected))


def test_sources_that_exist_in_the_corpus_pass(tmp_path: Path) -> None:
    cases = [golden_case(("web/a.html", "Section B"), ("web/a.html", "Page A"))]

    assert check_sources(cases, write_corpus(tmp_path), VERSION) == []


def test_unknown_page_is_reported(tmp_path: Path) -> None:
    problems = check_sources(
        [golden_case(("web/missing.html", "Section B"))], write_corpus(tmp_path), VERSION
    )

    assert problems == ["t001: page web/missing.html is not in the corpus"]


def test_unknown_heading_is_reported_with_the_closest_heading(tmp_path: Path) -> None:
    # Straight quotes instead of the curly ones on the page: an easy mistake when typing.
    problems = check_sources(
        [golden_case(("web/a.html", 'The "Quoted" Section'))], write_corpus(tmp_path), VERSION
    )

    [problem] = problems
    assert 'heading The "Quoted" Section is not on web/a.html' in problem
    assert "did you mean: The “Quoted” Section" in problem


# Which retrieved chunks count as the expected source


def chunk(page: str, heading_path: tuple[str, ...], content: str = "Text.") -> RetrievedChunk:
    return RetrievedChunk(1, page, REFERENCE + page, heading_path, content, 0.5)


def test_chunk_under_the_expected_heading_matches() -> None:
    source = ExpectedSource(page="web/a.html", heading="Section B")

    assert source.matches(chunk("web/a.html", ("Page A", "Section B")))
    assert source.matches(chunk("web/a.html", ("Page A", "Section B", "Deeper")))


def test_chunk_that_contains_the_heading_line_matches() -> None:
    # A chunk spanning two sections keeps only their common heading path, here the page title,
    # but its text still has the section's heading line.
    source = ExpectedSource(page="web/a.html", heading="Section B")
    content = "## Section A\n\nText.\n\n## Section B\n\nMore text."

    assert source.matches(chunk("web/a.html", ("Page A",), content))


def test_chunk_from_another_page_or_section_does_not_match() -> None:
    source = ExpectedSource(page="web/a.html", heading="Section B")

    assert not source.matches(chunk("web/other.html", ("Page A", "Section B")))
    assert not source.matches(chunk("web/a.html", ("Page A", "Section C")))
    assert not source.matches(chunk("web/a.html", ("Page A",), "Section B is mentioned here."))


def test_the_page_title_matches_only_the_page_intro() -> None:
    # Every chunk of a page has the title in its heading path, so matching on it would make
    # the whole page count as the expected source.
    source = ExpectedSource(page="web/a.html", heading="Page A")

    assert source.matches(chunk("web/a.html", ("Page A",), "# Page A\n\nIntro."))
    # Every chunk starts with the "# Page A" line, so the line alone must not count either.
    in_section_b = chunk("web/a.html", ("Page A", "Section B"), "# Page A\n\n## Section B")
    assert not source.matches(in_section_b)


def test_sources_that_match_no_ingested_chunk_are_reported() -> None:
    cases = [golden_case(("web/a.html", "Section B"), ("web/a.html", "Section C"))]
    chunks = [chunk("web/a.html", ("Page A", "Section B"))]

    assert check_against_chunks(cases, chunks) == [
        "t001: no ingested chunk matches web/a.html > Section C"
    ]


# The check command


def test_check_command_prints_a_summary_for_a_good_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unanswerable = case(id="t002", expected_sources=[], category="not_in_docs", answerable=False)
    golden = write_golden(tmp_path / "golden.jsonl", [case(), unanswerable])
    corpus = write_corpus(tmp_path / "corpus")

    exit_code = check_golden.main([str(golden), "--corpus", str(corpus), "--version", VERSION])

    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "2 cases, 1 answerable, 1 not in the docs" in printed
    assert "property: 1" in printed and "not_in_docs: 1" in printed


def test_check_command_lists_every_problem_and_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_heading = case(expected_sources=[{"page": "web/a.html", "heading": "Nope"}])
    golden = write_golden(tmp_path / "golden.jsonl", [bad_heading])
    corpus = write_corpus(tmp_path / "corpus")

    exit_code = check_golden.main([str(golden), "--corpus", str(corpus), "--version", VERSION])

    assert exit_code == 1
    assert "t001: heading Nope is not on web/a.html" in capsys.readouterr().out
