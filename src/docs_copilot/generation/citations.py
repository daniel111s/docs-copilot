"""Read the citations [n] out of a model answer and map them to the retrieved chunks.

A citation to a number that was not in the context is a bug (the model made a source up), so it
raises InvalidCitationError instead of being dropped quietly.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from docs_copilot.generation.prompt import NOT_FOUND_ANSWER
from docs_copilot.retrieval.vector import RetrievedChunk

CITATION = re.compile(r"\[(\d+)\]")

# Code can contain brackets that are not citations, e.g. args[0]. Remove code before searching.
FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]*`")


class InvalidCitationError(ValueError):
    """The answer cites a source number that was not given to the model."""


@dataclass(frozen=True)
class Citation:
    number: int  # as written in the answer, [1] is the first source
    chunk: RetrievedChunk


@dataclass(frozen=True)
class ParsedAnswer:
    text: str
    citations: list[Citation]  # each source once, in order of first use
    answered: bool  # False when the model said the sources do not contain the answer


def parse_answer(text: str, chunks: Sequence[RetrievedChunk]) -> ParsedAnswer:
    """A refusal is an answer that starts with the not-found sentence and cites nothing.

    Models sometimes add a sentence after it ("The sources do not mention X."); that is still a
    refusal. An answer that goes on to cite sources states facts from them, so it counts as an
    answer, and its citations are checked like any other.
    """
    prose = INLINE_CODE.sub("", FENCED_CODE.sub("", text))
    numbers = list(dict.fromkeys(int(match) for match in CITATION.findall(prose)))
    if text.strip().startswith(NOT_FOUND_ANSWER) and not numbers:
        return ParsedAnswer(text=text, citations=[], answered=False)

    invalid = [number for number in numbers if not 1 <= number <= len(chunks)]
    if invalid:
        cited = ", ".join(f"[{number}]" for number in invalid)
        raise InvalidCitationError(f"answer cites {cited}, but only {len(chunks)} sources exist")
    citations = [Citation(number=number, chunk=chunks[number - 1]) for number in numbers]
    return ParsedAnswer(text=text, citations=citations, answered=True)
