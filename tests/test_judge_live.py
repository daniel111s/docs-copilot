"""One real call to the configured judge model. Paid API: run only on purpose (pytest -m llm)."""

import pytest

from docs_copilot.config import get_settings
from docs_copilot.generation.llm_client import open_judge_client

pytestmark = pytest.mark.llm


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_judge_model_answers_and_reports_usage() -> None:
    settings = get_settings()

    async with open_judge_client(settings) as judge:
        completion = await judge.complete(
            system="Answer with one word.",
            prompt="Which build tool uses a file called pom.xml?",
            max_output_tokens=settings.judge_max_output_tokens,
        )

    assert "maven" in completion.text.lower()
    assert completion.input_tokens > 0
    assert completion.cost_usd > 0
