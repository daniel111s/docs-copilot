"""The golden set: hand-written questions with the expected answer and the expected sources.

One case per line of evals/golden/golden.jsonl:

    {"id": "...", "question": "...", "expected_answer": "...",
     "expected_sources": [{"page": "<path below the docs root>", "heading": "<heading text>"}],
     "category": "property", "answerable": true}

A source is a page plus a heading, not a chunk id: chunk ids change every time the corpus is
ingested again or chunked differently, while pages and headings stay the same for the pinned
Spring Boot version. Questions the docs do not answer have no sources, `answerable: false` and
the category `not_in_docs`; they test that the service says so instead of guessing.

A case with several expected sources lists alternatives: the docs answer the question in more
than one place, and retrieving any one of them counts as finding the answer.

golden_v2.jsonl adds optional labels to each case: `style`, `messy`, `author` and, for reworded
questions, `original_question`. They let the report show scores per kind of question.
"""

import difflib
import json
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError, model_validator

from docs_copilot.ingest.download import Manifest
from docs_copilot.ingest.html_parser import BlockKind, parse_page
from docs_copilot.ingest.pipeline import load_manifest, read_verified_page
from docs_copilot.retrieval.vector import RetrievedChunk

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Category(StrEnum):
    """What kind of question it is, so results can be compared per kind later."""

    PROPERTY = "property"  # a configuration property, e.g. server.port
    ANNOTATION = "annotation"  # an annotation or class name
    HOWTO = "howto"  # how to do a task
    CONCEPT = "concept"  # how something works or why
    NOT_IN_DOCS = "not_in_docs"  # the documentation does not answer it


class Style(StrEnum):
    """How the question is asked (v2 labels), to see which kinds of wording retrieval misses."""

    SYMPTOM = "symptom"  # describes what goes wrong, not the feature that fixes it
    TASK = "task"  # what the user wants to get done
    IDENTIFIER = "identifier"  # names a property or class, maybe an old or wrong one
    VAGUE = "vague"  # short, underspecified
    CONCEPT = "concept"  # how or why something works
    MULTI = "multi"  # needs two pieces of information
    NEAR_MISS = "near_miss"  # sounds answerable but the reference docs do not answer it


class Author(StrEnum):
    """Who wrote the question (v2 labels). Questions written with the docs open may be easier."""

    GEMINI = "gemini"  # written by Gemini without the docs, kept as written
    GEMINI_EDITED = "gemini_edited"  # written by Gemini, reworded in review so it can be graded
    CLAUDE = "claude"  # added in review, written with the docs open


class ExpectedSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    page: Text  # path below the docs root, e.g. "web/servlet.html"
    heading: Text  # exact heading text on that page, the page title included

    def matches(self, chunk: RetrievedChunk) -> bool:
        """True when the chunk comes from this page and from the section under this heading.

        The page title is the first heading of every chunk on the page, so as a source it means
        only the page intro: the chunks with no other heading.
        """
        if chunk.source_path != self.page:
            return False
        if chunk.heading_path[:1] == (self.heading,):
            return chunk.heading_path == (self.heading,)
        if self.heading in chunk.heading_path:
            return True
        # A chunk that spans several sections keeps only their common heading path, but its
        # text has a Markdown heading line ("### Heading") for every section in it.
        return any(is_heading_line(line, self.heading) for line in chunk.content.splitlines())


def is_heading_line(line: str, heading: str) -> bool:
    return line.startswith("#") and line.lstrip("#").strip() == heading


class GoldenCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Text
    question: Text
    expected_answer: Text
    expected_sources: list[ExpectedSource]
    category: Category
    answerable: bool
    # Labels added in golden_v2.jsonl. The frozen v1 file has none of them.
    style: Style | None = None
    messy: bool | None = None  # typos, missing punctuation, chat-like wording
    author: Author | None = None
    original_question: Text | None = None  # the wording before review, for reworded questions

    @model_validator(mode="after")
    def sources_match_answerable(self) -> Self:
        if self.answerable and not self.expected_sources:
            raise ValueError("an answerable question needs at least one of expected_sources")
        if not self.answerable and self.expected_sources:
            raise ValueError("a question with answerable=false must have no expected_sources")
        if self.answerable == (self.category is Category.NOT_IN_DOCS):
            raise ValueError("category not_in_docs is for, and only for, answerable=false")
        return self


class GoldenSetError(ValueError):
    """The golden file has problems. All of them are listed, not only the first one."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def load_golden(path: Path) -> list[GoldenCase]:
    """Read and validate every case. Raises GoldenSetError listing every problem found."""
    cases: list[GoldenCase] = []
    problems: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate(json.loads(line)))
        except json.JSONDecodeError as error:
            problems.append(f"line {line_number}: not valid JSON ({error.msg})")
        except ValidationError as error:
            problems.append(f"line {line_number}: {describe(error)}")

    counts = Counter(case.id for case in cases)
    problems.extend(f"id {case_id} is used {n} times" for case_id, n in counts.items() if n > 1)
    if problems:
        raise GoldenSetError(problems)
    return cases


def describe(error: ValidationError) -> str:
    """pydantic's errors in one line: 'field: message; field: message'."""
    parts = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"]) or "case"
        parts.append(f"{field}: {item['msg']}")
    return "; ".join(parts)


def check_sources(cases: list[GoldenCase], corpus_dir: Path, version: str) -> list[str]:
    """Problems with expected sources: pages missing from the corpus, headings not on the page."""
    manifest = load_manifest(corpus_dir, version)
    headings = headings_by_page(corpus_dir, manifest)
    problems: list[str] = []
    for case in cases:
        for source in case.expected_sources:
            if source.page not in headings:
                problems.append(f"{case.id}: page {source.page} is not in the corpus")
            elif source.heading not in headings[source.page]:
                problems.append(
                    f"{case.id}: heading {source.heading} is not on {source.page}"
                    + suggestion(source.heading, headings[source.page])
                )
    return problems


def headings_by_page(corpus_dir: Path, manifest: Manifest) -> dict[str, list[str]]:
    """Every heading of every downloaded page, the page title included."""
    result: dict[str, list[str]] = {}
    for page in manifest.pages:
        parsed = parse_page(read_verified_page(corpus_dir, page))
        result[page.path] = [b.text for b in parsed.blocks if b.kind is BlockKind.HEADING]
    return result


def suggestion(heading: str, candidates: list[str]) -> str:
    close = difflib.get_close_matches(heading, candidates, n=1, cutoff=0.6)
    return f" (did you mean: {close[0]})" if close else ""


def check_against_chunks(cases: list[GoldenCase], chunks: list[RetrievedChunk]) -> list[str]:
    """Problems for expected sources that no ingested chunk matches.

    Retrieval could never find such a source, so its case would fail for every variant. It
    happens when the chunker loses a heading (see docs/failure-modes.md).
    """
    problems = []
    for case in cases:
        for source in case.expected_sources:
            if not any(source.matches(chunk) for chunk in chunks):
                problems.append(
                    f"{case.id}: no ingested chunk matches {source.page} > {source.heading}"
                )
    return problems
