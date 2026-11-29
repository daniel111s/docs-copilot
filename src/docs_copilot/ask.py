"""Ask one question from the command line: uv run python -m docs_copilot.ask "How do I ...?"

Calls the Voyage API (question embedding) and the configured LLM, so it uses the free tiers
and should be run on purpose, not in a loop.
"""

import argparse
import asyncio
import logging
from functools import partial

import httpx

from docs_copilot.config import get_settings
from docs_copilot.db import connect
from docs_copilot.embeddings import create_embedder
from docs_copilot.generation.answer import AskResult, answer_question
from docs_copilot.generation.llm_client import create_llm_client
from docs_copilot.generation.prompt import load_prompt
from docs_copilot.ingest.tokens import load_token_counter
from docs_copilot.retrieval.vector import retrieve_by_vector

HTTP_TIMEOUT_SECONDS = 60.0


def format_result(result: AskResult) -> str:
    """The answer, the sources it cites, and what the call cost."""
    lines = [result.answer.text.strip(), ""]
    if result.answer.citations:
        lines.append("Sources:")
        for citation in result.answer.citations:
            chunk = citation.chunk
            heading = " > ".join(chunk.heading_path)
            lines.append(f"  [{citation.number}] {heading} ({chunk.source_url})")
        lines.append("")
    completion = result.completion
    if completion is not None:
        lines.append(
            f"{completion.model}: {completion.input_tokens} in, {completion.output_tokens} out, "
            f"{completion.thinking_tokens} thinking tokens, ${completion.cost_usd:.6f} at list "
            f"price, LLM {completion.latency_ms:.0f} ms, retrieval {result.retrieval_ms:.0f} ms"
        )
    return "\n".join(lines)


async def run(question: str) -> AskResult:
    settings = get_settings()
    count_tokens = load_token_counter(settings.tokenizer_path, settings.tokenizer_sha256)
    system_prompt = load_prompt(settings.prompts_dir, settings.answer_prompt_version)
    with (
        httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as sync_http,
        connect(settings.database_url) as connection,
    ):
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as async_http:
            retrieve = partial(
                retrieve_by_vector,
                connection,
                create_embedder(settings, sync_http, count_tokens),
                corpus_version=settings.spring_boot_version,
                k=settings.retrieval_top_k,
            )
            return await answer_question(
                question,
                retrieve=retrieve,
                llm=create_llm_client(settings, async_http),
                system_prompt=system_prompt,
                max_output_tokens=settings.llm_max_output_tokens,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question about Spring Boot.")
    parser.add_argument("question")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    print(format_result(asyncio.run(run(args.question))))


if __name__ == "__main__":
    main()
