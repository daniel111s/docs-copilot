"""Prompt building and citation parsing tests. No network, no database."""

from pathlib import Path

import pytest

from docs_copilot.generation.citations import InvalidCitationError, parse_answer
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER, build_user_prompt, load_prompt
from docs_copilot.retrieval.vector import RetrievedChunk

PROMPTS = Path("prompts")
URL = "https://docs.spring.io/spring-boot/3.5/reference/"


def retrieved(chunk_id: int, heading: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="web/servlet.html",
        source_url=URL + "web/servlet.html",
        heading_path=("Servlet Web Applications", heading),
        content=content,
        score=0.5,
    )


CHUNKS = [
    retrieved(101, "Customizing Embedded Servlet Containers", "Set server.port to change it."),
    retrieved(202, "Embedded Reactive Server Support", "Reactive servers use the same port."),
    retrieved(303, "Logging", "Use logging.level to set levels."),
]


# Prompt


def test_answer_prompt_v1_states_the_rules_and_the_exact_not_found_sentence() -> None:
    prompt = load_prompt(PROMPTS, "answer_v1")

    assert NOT_FOUND_ANSWER in prompt
    assert "only" in prompt.lower()
    assert "[2]" in prompt  # shows the citation format by example


def test_unknown_prompt_version_is_an_error() -> None:
    with pytest.raises(FileNotFoundError, match="answer_v99"):
        load_prompt(PROMPTS, "answer_v99")


def test_user_prompt_numbers_the_sources_from_one() -> None:
    text = build_user_prompt("How do I change the port?", CHUNKS[:2])

    assert text.startswith("Question: How do I change the port?")
    assert "[1] Servlet Web Applications > Customizing Embedded Servlet Containers" in text
    assert "[2] Servlet Web Applications > Embedded Reactive Server Support" in text
    assert "Set server.port to change it." in text
    assert URL + "web/servlet.html" in text
    assert "[3]" not in text


# Citations


def test_citations_map_to_chunks_in_order_of_first_use() -> None:
    answer = parse_answer("Set server.port [2]. It works for both [1][2].", CHUNKS)

    assert [c.number for c in answer.citations] == [2, 1]
    assert [c.chunk.chunk_id for c in answer.citations] == [202, 101]
    assert answer.answered


def test_citation_outside_the_context_is_an_error() -> None:
    with pytest.raises(InvalidCitationError, match=r"\[4\]"):
        parse_answer("Use server.port [4].", CHUNKS)


def test_citation_zero_is_an_error() -> None:
    with pytest.raises(InvalidCitationError, match=r"\[0\]"):
        parse_answer("Use server.port [0].", CHUNKS)


def test_brackets_inside_code_are_not_citations() -> None:
    text = (
        "Read the first argument [1]:\n"
        "```java\nString first = args[0];\nint x = values[7];\n```\n"
        "or inline `args[9]` [3]."
    )

    answer = parse_answer(text, CHUNKS)

    assert [c.number for c in answer.citations] == [1, 3]


def test_not_found_answer_is_recognised() -> None:
    answer = parse_answer(f"  {NOT_FOUND_ANSWER}\n", CHUNKS)

    assert not answer.answered
    assert answer.citations == []


def test_not_found_sentence_followed_by_an_explanation_without_citations_is_a_refusal() -> None:
    # Seen with answer_v2 (G51, G70): the model refuses, then says what the sources lack.
    text = f"{NOT_FOUND_ANSWER} The provided sources do not mention Spring Cloud Gateway."

    answer = parse_answer(text, CHUNKS)

    assert not answer.answered
    assert answer.text == text  # kept as written, the explanation helps the user


def test_not_found_sentence_followed_by_cited_claims_is_an_answer() -> None:
    answer = parse_answer(f"{NOT_FOUND_ANSWER} But you can set server.port [1].", CHUNKS)

    assert answer.answered  # it still states facts from the sources
    assert [c.number for c in answer.citations] == [1]


def test_the_not_found_sentence_later_in_an_answer_is_not_a_refusal() -> None:
    answer = parse_answer(f"Set server.port [1]. {NOT_FOUND_ANSWER}", CHUNKS)

    assert answer.answered


def test_answer_without_citations_is_kept_and_marked() -> None:
    answer = parse_answer("Set server.port.", CHUNKS)

    assert answer.answered
    assert answer.citations == []


@pytest.mark.parametrize("path", sorted(PROMPTS.glob("answer_v*.txt")), ids=lambda p: p.stem)
def test_every_answer_prompt_asks_for_the_exact_not_found_sentence(path: Path) -> None:
    # parse_answer recognises a refusal by this exact opening sentence, so every version needs it.
    assert NOT_FOUND_ANSWER in load_prompt(PROMPTS, path.stem)


def test_answer_prompt_v2_allows_a_partial_answer_from_the_sources_only() -> None:
    prompt = load_prompt(PROMPTS, "answer_v2").lower()

    assert "part" in prompt  # answer the covered part, say what is not covered
    assert "own knowledge" in prompt  # still nothing from outside the sources
