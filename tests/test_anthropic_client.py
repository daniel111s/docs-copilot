"""AnthropicClient tests. The SDK sends its requests to an httpx2 MockTransport, not the network.

The anthropic SDK is built on httpx2 (a fork of httpx), so respx, which patches httpx, cannot
see its requests. A MockTransport answers them instead and records what was sent.
"""

import json
from collections.abc import AsyncIterator, Callable

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.generation.llm_client import (
    AnthropicClient,
    GeminiClient,
    LLMError,
    open_judge_client,
)

MODEL = "claude-haiku-5-5"

# What the make_client fixture gives a test: a fake API in, a client that talks to it out.
MakeClient = Callable[["FakeAnthropicApi"], "AnthropicClient"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def claude_message(
    content: list[dict[str, object]],
    *,
    stop_reason: str = "end_turn",
    input_tokens: int = 1000,
    output_tokens: int = 300,
    thinking_tokens: int = 100,
) -> dict[str, object]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "output_tokens_details": {"thinking_tokens": thinking_tokens},
        },
    }


class FakeAnthropicApi:
    """Answers every request with the next prepared response and keeps the request bodies."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, object]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        return self.responses.pop(0)


@pytest.fixture
async def make_client() -> AsyncIterator[MakeClient]:
    """A factory: make_client(api) gives an AnthropicClient whose SDK talks to `api`."""
    opened: list[anthropic.AsyncAnthropic] = []

    def make(api: FakeAnthropicApi) -> AnthropicClient:
        sdk = anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,  # the SDK's own retries are its business, not this test's
            http_client=anthropic.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(api.handle)
            ),
        )
        opened.append(sdk)
        return AnthropicClient(
            sdk,
            model=MODEL,
            effort="low",
            price_input_per_million=0.10,
            price_output_per_million=0.50,
        )

    yield make
    for sdk in opened:
        await sdk.close()


def ok(content: list[dict[str, object]], **usage: object) -> httpx2.Response:
    return httpx2.Response(200, json=claude_message(content, **usage))  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_sends_system_prompt_question_and_effort_without_sampling_parameters(
    make_client: MakeClient,
) -> None:
    api = FakeAnthropicApi(ok([{"type": "text", "text": "Use server.port [1]."}]))

    await make_client(api).complete(system="Rules.", prompt="Question?", max_output_tokens=2048)

    assert api.bodies == [
        {
            "model": MODEL,
            "max_tokens": 2048,
            "system": "Rules.",
            "messages": [{"role": "user", "content": "Question?"}],
            "output_config": {"effort": "low"},
        }
    ]


@pytest.mark.anyio
async def test_returns_the_text_with_tokens_and_cost(make_client: MakeClient) -> None:
    api = FakeAnthropicApi(ok([{"type": "text", "text": "Use server.port [1]."}]))

    completion = await make_client(api).complete(system="s", prompt="p", max_output_tokens=100)

    assert completion.text == "Use server.port [1]."
    assert completion.model == MODEL
    assert completion.input_tokens == 1000
    # output_tokens from the API includes thinking; Completion keeps the two apart.
    assert completion.output_tokens == 200
    assert completion.thinking_tokens == 100
    # 1000 x $0.10 + 300 x $0.50, per million tokens: thinking is billed as output.
    assert completion.cost_usd == pytest.approx((1000 * 0.10 + 300 * 0.50) / 1_000_000)
    assert completion.finish_reason == "END_TURN"
    assert completion.latency_ms >= 0


@pytest.mark.anyio
async def test_thinking_blocks_are_not_part_of_the_answer(make_client: MakeClient) -> None:
    api = FakeAnthropicApi(
        ok(
            [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "First part. "},
                {"type": "text", "text": "Second part."},
            ]
        )
    )

    completion = await make_client(api).complete(system="s", prompt="p", max_output_tokens=100)

    assert completion.text == "First part. Second part."


@pytest.mark.anyio
async def test_cut_off_answer_keeps_the_finish_reason_the_pipeline_checks(
    make_client: MakeClient,
) -> None:
    api = FakeAnthropicApi(ok([{"type": "text", "text": "Half an ans"}], stop_reason="max_tokens"))

    completion = await make_client(api).complete(system="s", prompt="p", max_output_tokens=10)

    assert completion.finish_reason == "MAX_TOKENS"  # the value answer.py looks for


@pytest.mark.anyio
async def test_answer_without_text_is_an_error(make_client: MakeClient) -> None:
    # Thinking can use up max_tokens before any text is written.
    api = FakeAnthropicApi(
        ok([{"type": "thinking", "thinking": "", "signature": "s"}], stop_reason="max_tokens")
    )

    with pytest.raises(LLMError, match="no text.*max_tokens"):
        await make_client(api).complete(system="s", prompt="p", max_output_tokens=10)


@pytest.mark.anyio
async def test_refusal_is_an_error(make_client: MakeClient) -> None:
    api = FakeAnthropicApi(ok([{"type": "text", "text": "I can't help."}], stop_reason="refusal"))

    with pytest.raises(LLMError, match="refus"):
        await make_client(api).complete(system="s", prompt="p", max_output_tokens=100)


@pytest.mark.anyio
@pytest.mark.parametrize("status", [400, 401, 429, 529])
async def test_api_errors_become_llm_errors_with_the_status(
    make_client: MakeClient, status: int
) -> None:
    error = {"type": "error", "error": {"type": "some_error", "message": "went wrong"}}
    api = FakeAnthropicApi(httpx2.Response(status, json=error))

    with pytest.raises(LLMError, match=str(status)):
        await make_client(api).complete(system="s", prompt="p", max_output_tokens=100)


def settings(**values: object) -> Settings:
    """Settings for the direct Anthropic judge, which OpenRouter replaced as the default."""
    direct = {"judge_provider": "anthropic", "judge_model": "claude-haiku-5-5"}
    return Settings(_env_file=None, database_url="postgresql://x/y", **(direct | values))  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_judge_needs_the_anthropic_key() -> None:
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        async with open_judge_client(settings(anthropic_api_key=None)):
            pass


@pytest.mark.anyio
async def test_direct_judge_is_claude_haiku_with_low_effort() -> None:
    async with open_judge_client(settings(anthropic_api_key=SecretStr("k"))) as judge:
        assert isinstance(judge, AnthropicClient)
        assert judge.model == "claude-haiku-5-5"
        assert judge.effort == "low"
        assert judge.client.max_retries == 5  # 429, 5xx and network errors are retried


@pytest.mark.anyio
async def test_judge_can_be_switched_to_gemini() -> None:
    values = {"judge_provider": "gemini", "judge_model": "gemini-3.5-flash-lite"}
    async with open_judge_client(settings(gemini_api_key=SecretStr("k"), **values)) as judge:
        assert isinstance(judge, GeminiClient)
        assert judge.model == "gemini-3.5-flash-lite"
