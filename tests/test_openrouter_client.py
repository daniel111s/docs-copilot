"""OpenRouterClient tests. respx replaces the OpenRouter API; sleeps are recorded, not waited."""

import json
import logging

import httpx
import pytest
import respx
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.generation.llm_client import (
    EmptyCompletionError,
    LLMError,
    OpenRouterClient,
    create_llm_client,
    open_judge_client,
)

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-3.5-flash-lite"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def openrouter_answer(
    content: str | None,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 1000,
    completion_tokens: int = 300,
    reasoning_tokens: int = 100,
    cost: float = 0.00042,
    provider: str = "Google AI Studio",
) -> httpx.Response:
    body = {
        "id": "gen-test",
        "model": MODEL,
        "provider": provider,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "cost": cost,
        },
    }
    return httpx.Response(200, json=body)


class RecordedSleep:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def make_client(
    http: httpx.AsyncClient,
    *,
    routing_provider: str | None = "google-ai-studio",
    sleep: RecordedSleep | None = None,
) -> OpenRouterClient:
    return OpenRouterClient(
        http,
        api_key="test-key",
        model=MODEL,
        reasoning_effort="minimal",
        routing_provider=routing_provider,
        sleep=sleep or RecordedSleep(),
    )


@pytest.mark.anyio
@respx.mock
async def test_sends_messages_effort_and_a_pinned_provider() -> None:
    route = respx.post(URL).mock(return_value=openrouter_answer("Use server.port [1]."))

    async with httpx.AsyncClient() as http:
        await make_client(http).complete(system="Rules.", prompt="Question?", max_output_tokens=512)

    request = route.calls[0].request
    assert request.headers["Authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Rules."},
            {"role": "user", "content": "Question?"},
        ],
        "max_completion_tokens": 512,
        "reasoning": {"effort": "minimal", "exclude": True},
        "provider": {
            "only": ["google-ai-studio"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    }


@pytest.mark.anyio
@respx.mock
async def test_without_a_pinned_provider_openrouter_chooses() -> None:
    route = respx.post(URL).mock(return_value=openrouter_answer("ok"))

    async with httpx.AsyncClient() as http:
        await make_client(http, routing_provider=None).complete(
            system="s", prompt="p", max_output_tokens=64
        )

    assert "provider" not in json.loads(route.calls[0].request.content)


@pytest.mark.anyio
@respx.mock
async def test_returns_text_tokens_the_billed_cost_and_the_provider() -> None:
    respx.post(URL).mock(return_value=openrouter_answer("Use server.port [1]."))

    async with httpx.AsyncClient() as http:
        completion = await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)

    assert completion.text == "Use server.port [1]."
    assert completion.model == MODEL
    assert completion.input_tokens == 1000
    # completion_tokens includes reasoning; Completion keeps the two apart.
    assert (completion.output_tokens, completion.thinking_tokens) == (200, 100)
    assert completion.cost_usd == pytest.approx(0.00042)  # what OpenRouter billed
    assert completion.finish_reason == "STOP"
    assert completion.provider == "Google AI Studio"


@pytest.mark.anyio
@respx.mock
async def test_cut_off_answer_reports_max_tokens_as_the_pipeline_expects() -> None:
    respx.post(URL).mock(return_value=openrouter_answer("Half an ans", finish_reason="length"))

    async with httpx.AsyncClient() as http:
        completion = await make_client(http).complete(system="s", prompt="p", max_output_tokens=4)

    assert completion.finish_reason == "MAX_TOKENS"  # the value answer.py looks for


@pytest.mark.anyio
@respx.mock
async def test_answer_without_text_is_an_error() -> None:
    # Reasoning can use up the whole budget: finish_reason "length" and empty content.
    respx.post(URL).mock(return_value=openrouter_answer(None, finish_reason="length"))

    async with httpx.AsyncClient() as http:
        with pytest.raises(EmptyCompletionError, match="no text.*length"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=4)


@pytest.mark.anyio
@respx.mock
async def test_error_inside_a_200_response_is_an_error() -> None:
    error = {"error": {"code": 502, "message": "upstream provider failed"}}
    respx.post(URL).mock(return_value=httpx.Response(200, json=error))

    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="upstream provider failed"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)


@pytest.mark.anyio
@respx.mock
async def test_error_on_the_choice_is_an_error() -> None:
    body = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "partial"},
                "finish_reason": "error",
                "error": {"code": 500, "message": "stream broke"},
            }
        ]
    }
    respx.post(URL).mock(return_value=httpx.Response(200, json=body))

    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="stream broke"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)


@pytest.mark.anyio
@respx.mock
async def test_rate_limit_and_server_errors_are_retried() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "3"}, json={"error": {"message": "slow"}}),
            httpx.Response(503, json={"error": {"message": "no provider"}}),
            openrouter_answer("ok"),
        ]
    )
    sleep = RecordedSleep()

    async with httpx.AsyncClient() as http:
        completion = await make_client(http, sleep=sleep).complete(
            system="s", prompt="p", max_output_tokens=64
        )

    assert completion.text == "ok"
    assert sleep.seconds == [3.0, 2.0]  # Retry-After first, then the second backoff step


@pytest.mark.anyio
@respx.mock
async def test_each_retry_is_logged_as_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "slow"}}),
            openrouter_answer("ok"),
        ]
    )

    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient() as http:
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)

    [retry] = [r for r in caplog.records if getattr(r, "event", None) == "llm.retry"]
    assert retry.levelno == logging.WARNING
    assert retry.fields == {  # type: ignore[attr-defined]
        "url": URL,
        "attempt": 1,
        "problem": "HTTP 429: slow",
        "wait_s": 1.0,
    }


@pytest.mark.anyio
@respx.mock
async def test_missing_credits_are_not_retried() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(402, json={"error": {"code": 402, "message": "no credits"}})
    )

    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="402.*no credits"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)

    assert route.call_count == 1


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url="postgresql://x/y", **values)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_answers_go_through_openrouter_by_default() -> None:
    async with httpx.AsyncClient() as http:
        client = create_llm_client(settings(openrouter_api_key=SecretStr("k")), http)

    assert isinstance(client, OpenRouterClient)
    assert client.model == "google/gemini-3.5-flash-lite"
    assert client.reasoning_effort == "minimal"
    assert client.routing_provider == "google-ai-studio"


@pytest.mark.anyio
async def test_answers_need_the_openrouter_key() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
            create_llm_client(settings(openrouter_api_key=None), http)


@pytest.mark.anyio
async def test_judge_is_qwen_through_openrouter_by_default() -> None:
    async with open_judge_client(settings(openrouter_api_key=SecretStr("k"))) as judge:
        assert isinstance(judge, OpenRouterClient)
        assert judge.model == "qwen/qwen4-35b-a3b"  # chosen by calibration in DC-18
        assert judge.reasoning_effort == "low"
        assert judge.routing_provider == "alibaba"


@pytest.mark.anyio
async def test_judge_needs_the_openrouter_key() -> None:
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        async with open_judge_client(settings(openrouter_api_key=None)):
            pass
