import asyncio

import httpx
import pytest
from pydantic import BaseModel

from orderpulse.agent.llm import LLMError, OfflineLLM, OpenAICompatibleClient, build_llm
from orderpulse.config import Settings
from orderpulse.core.decorators import async_retry_with_backoff, log_execution_latency, ttl_cache
from orderpulse.core.types import Message


async def test_retry_then_succeed():
    calls = []

    @async_retry_with_backoff(max_attempts=3, base_delay=0, retry_on=(ValueError,))
    async def flaky(x: int) -> int:
        calls.append(x)
        if len(calls) < 3:
            raise ValueError
        return x

    assert await flaky(7) == 7 and len(calls) == 3
    assert flaky.__name__ == "flaky"


async def test_retry_gives_up():
    @async_retry_with_backoff(max_attempts=2, base_delay=0, retry_on=(ValueError,))
    async def broken() -> None:
        raise ValueError("x")

    with pytest.raises(ValueError):
        await broken()


async def test_ttl_cache_and_latency_log():
    calls = []

    @ttl_cache(ttl_seconds=0.05, maxsize=1)
    @log_execution_latency
    async def square(x: int) -> int:
        calls.append(x)
        return x * x

    assert [await square(2), await square(2)] == [4, 4] and calls == [2]
    await asyncio.sleep(0.06)
    await square(2)
    await square(3)
    await square(2)
    assert calls == [2, 2, 3, 2]


class Out(BaseModel):
    a: int


async def test_openai_client_and_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})

    client = OpenAICompatibleClient("k", "m", "http://test", 1)
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://t")
    messages = [Message(role="system", content="s"), Message(role="user", content="u")]
    assert (await client.complete(messages, [], Out)).content == '{"a": 1}'
    assert [p async for p in client.stream(messages)] == ['{"a": 1}']
    client.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500)), base_url="http://t"
    )
    with pytest.raises(LLMError):
        await client.complete(messages, [])


async def test_offline_llm():
    llm = OfflineLLM()
    with pytest.raises(LLMError):
        await llm.complete([Message(role="user", content="no facts")], [])
    assert "".join([p async for p in llm.stream([Message(role="user", content="a b")])]) == "a b "
    assert isinstance(build_llm(Settings(llm_provider="offline")), OfflineLLM)


def test_openai_provider_requires_model():
    with pytest.raises(ValueError):
        OpenAICompatibleClient(None, None, None, 1)


async def test_anthropic_client(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    from types import SimpleNamespace

    from orderpulse.agent.llm import AnthropicClient
    from orderpulse.agent.schemas import ResolutionDecision

    client = AnthropicClient("test-key", None, 1)
    seen = {}

    async def create(**kwargs):
        seen.update(kwargs)
        block = SimpleNamespace(type="text", text="{}")
        return SimpleNamespace(stop_reason=seen.pop("stop", "end_turn"), content=[block], model="m")

    monkeypatch.setattr(client.client.beta.messages, "create", create)
    messages = [Message(role="system", content="s"), Message(role="user", content="u")]
    assert (await client.complete(messages, [], ResolutionDecision)).content == "{}"
    assert seen["system"] == "s" and seen["output_config"]["format"]["type"] == "json_schema"

    async def refuse(**kwargs):
        return SimpleNamespace(stop_reason="refusal", content=[], model="m")

    monkeypatch.setattr(client.client.beta.messages, "create", refuse)
    with pytest.raises(LLMError):
        await client.complete(messages, [])
    assert anthropic
