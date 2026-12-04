"""One real call to the answer model and one to the judge. Paid API: run on purpose only
(pytest -m llm). They check what unit tests cannot: that the configured provider really runs
the model, and that reasoning settings are accepted.
"""

import httpx
import pytest

from docs_copilot.config import get_settings
from docs_copilot.generation.llm_client import create_llm_client, open_judge_client

pytestmark = pytest.mark.llm

QUESTION = "Which build tool uses a file called pom.xml?"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_answer_model_answers_and_reports_usage() -> None:
    settings = get_settings()

    async with httpx.AsyncClient(timeout=60.0) as http:
        completion = await create_llm_client(settings, http).complete(
            system="Answer with one word.",
            prompt=QUESTION,
            max_output_tokens=settings.llm_max_output_tokens,
        )

    assert "maven" in completion.text.lower()
    assert completion.input_tokens > 0
    assert completion.cost_usd > 0
    print(completion)  # shown with pytest -s: provider, tokens, thinking tokens, cost


@pytest.mark.anyio
async def test_the_judge_model_answers_and_reports_usage() -> None:
    settings = get_settings()

    async with open_judge_client(settings) as judge:
        completion = await judge.complete(
            system="Answer with one word.",
            prompt=QUESTION,
            max_output_tokens=settings.judge_max_output_tokens,
        )

    assert "maven" in completion.text.lower()
    assert completion.input_tokens > 0
    assert completion.cost_usd > 0
    print(completion)
