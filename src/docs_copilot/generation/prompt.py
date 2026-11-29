"""Prompts: versioned system prompts from files, and the user message with numbered sources.

Prompt files live in prompts/ and are never edited once used: a change is a new file
(answer_v2.txt) and a new ANSWER_PROMPT_VERSION, so eval results stay comparable.
"""

from collections.abc import Sequence
from pathlib import Path

from docs_copilot.retrieval.vector import RetrievedChunk

# The exact sentence the answer prompt asks for when the sources do not hold the answer.
# A test checks that the prompt file contains it, so the two cannot drift apart.
NOT_FOUND_ANSWER = "I could not find the answer in the Spring Boot reference documentation."


def load_prompt(prompts_dir: Path, version: str) -> str:
    """The text of prompts/<version>.txt, for example version='answer_v1'."""
    path = prompts_dir / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"no prompt file {path} for version {version}")
    return path.read_text(encoding="utf-8").strip()


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """The question followed by the sources, numbered from 1 in retrieval order.

    The number is the only link between a citation [n] in the answer and a chunk, which keeps
    the format the same for every LLM provider.
    """
    sources = "\n\n".join(
        f"[{number}] {' > '.join(chunk.heading_path)} ({chunk.source_url})\n{chunk.content}"
        for number, chunk in enumerate(chunks, start=1)
    )
    return f"Question: {question}\n\nSources:\n\n{sources}"
