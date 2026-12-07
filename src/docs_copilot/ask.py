"""Ask one question from the command line: uv run python -m docs_copilot.ask "How do I ...?"

Calls the Voyage API (question embedding, and reranking in the *_rerank variants) and the
configured LLM, so it costs a fraction of a cent and should be run on purpose, not in a loop.
With Langfuse keys set, the question is also sent to Langfuse as a trace.
"""

import argparse
import asyncio
import logging
from functools import partial

import httpx
import psycopg

from docs_copilot.config import get_settings
from docs_copilot.embeddings import create_query_embedder
from docs_copilot.generation.answer import AskResult, answer_question
from docs_copilot.generation.llm_client import create_llm_client
from docs_copilot.generation.prompt import load_prompt
from docs_copilot.logging_setup import configure_logging
from docs_copilot.retrieval.rerank import create_reranker
from docs_copilot.retrieval.variants import retrieve_with_variant
from docs_copilot.telemetry import configure_tracing, shutdown_tracing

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
    system_prompt = load_prompt(settings.prompts_dir, settings.answer_prompt_version)
    async with (
        httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as http,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        retrieve = partial(
            retrieve_with_variant,
            settings.retrieval_variant,
            connection,
            create_query_embedder(settings, http),
            create_reranker(settings, http),
            corpus_version=settings.spring_boot_version,
            k=settings.retrieval_top_k,
        )
        return await answer_question(
            question,
            retrieve=retrieve,
            llm=create_llm_client(settings, http),
            system_prompt=system_prompt,
            max_output_tokens=settings.llm_max_output_tokens,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question about Spring Boot.")
    parser.add_argument("question")
    args = parser.parse_args()
    configure_logging(console="text", level=logging.WARNING)  # stdout is the answer
    tracer_provider = configure_tracing(get_settings())
    try:
        print(format_result(asyncio.run(run(args.question))))
    finally:
        shutdown_tracing(tracer_provider)  # a short command: send the trace before exiting


if __name__ == "__main__":
    main()
