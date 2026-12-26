"""LLM clients: offline rule planner, Anthropic and OpenAI-compatible (incl. Ollama)."""

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel

from orderpulse.agent.policy import propose
from orderpulse.config import Settings
from orderpulse.core.decorators import async_retry_with_backoff
from orderpulse.core.protocols import LLMClient
from orderpulse.core.types import LLMResponse, Message, PolicyChunk, ToolSpec

ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-6"


class LLMError(RuntimeError):
    """The provider failed or returned nothing usable."""


class OfflineLLM:
    """Deterministic stand-in that applies the rule table. No network, no language model."""

    name = "offline-rules"

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Read ``<facts>`` and ``<policy>`` from the prompt and return a decision."""
        text = messages[-1].content
        facts_match = re.search(r"<facts>(.*?)</facts>", text, re.DOTALL)
        if facts_match is None:
            raise LLMError("prompt has no <facts> block")
        clauses = [
            PolicyChunk(clause_id=cid, section="", text="")
            for cid in re.findall(r"^\[([A-Z0-9.-]+)\]", text, re.MULTILINE)
        ]
        return LLMResponse(
            content=json.dumps(propose(json.loads(facts_match[1]), clauses), ensure_ascii=False),
            model=self.name,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield the last message word by word."""
        for word in messages[-1].content.split(" "):
            yield word + " "


class AnthropicClient:
    """Claude through the official SDK (install the ``llm`` extra)."""

    def __init__(self, api_key: str | None, model: str | None, timeout: float) -> None:
        """Create the SDK client; with no key the SDK resolves its own credentials."""
        import anthropic

        self._sdk: Any = anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model or ANTHROPIC_DEFAULT_MODEL

    def _split(self, messages: list[Message]) -> tuple[str, list[dict[str, str]]]:
        system = "\n".join(m.content for m in messages if m.role == "system")
        return system, [m.model_dump() for m in messages if m.role != "system"]

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """One completion, using structured outputs when a model class is given."""
        system, chat = self._split(messages)
        output: dict[str, Any] = {"effort": "low"}
        if response_model is not None:
            output["format"] = {
                "type": "json_schema",
                "schema": self._sdk.transform_schema(response_model),
            }
        try:
            response = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system,
                messages=chat,
                output_config=output,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except self._sdk.APIError as error:
            raise LLMError(type(error).__name__) from error
        if response.stop_reason != "end_turn":
            raise LLMError(f"unusable stop_reason {response.stop_reason}")
        text = "".join(b.text for b in response.content if b.type == "text")
        return LLMResponse(content=text, model=response.model)

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream text deltas."""
        system, chat = self._split(messages)
        async with self.client.messages.stream(
            model=self.model, max_tokens=2048, system=system, messages=chat
        ) as stream:
            async for piece in stream.text_stream:
                yield piece


class OpenAICompatibleClient:
    """Any ``/chat/completions`` endpoint: OpenAI, or Ollama via ``LLM_BASE_URL``."""

    def __init__(
        self, api_key: str | None, model: str | None, base_url: str | None, timeout: float
    ) -> None:
        """Configure the HTTP client. ``MODEL_NAME`` is required."""
        if not model:
            raise ValueError("set MODEL_NAME for the openai provider")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url or "https://api.openai.com/v1", headers=headers, timeout=timeout
        )

    @async_retry_with_backoff(max_attempts=2, base_delay=0.2)
    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        response = await self.client.post("/chat/completions", json=body)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """One completion in JSON mode when a model class is given."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
        }
        if response_model is not None:
            schema = json.dumps(response_model.model_json_schema())
            body["messages"][0]["content"] += f"\nJSON schema: {schema}"
            body["response_format"] = {"type": "json_object"}
        try:
            data = await self._post(body)
            content = str(data["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise LLMError(type(error).__name__) from error
        return LLMResponse(content=content, model=self.model)

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield the completion as one piece."""
        yield (await self.complete(messages, [])).content


def build_llm(settings: Settings) -> LLMClient:
    """Create the client selected by ``ORDERPULSE_LLM_PROVIDER``."""
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    if settings.llm_provider == "anthropic":
        return AnthropicClient(key or None, settings.model_name, settings.llm_timeout_s)
    if settings.llm_provider == "openai":
        return OpenAICompatibleClient(
            key, settings.model_name, settings.llm_base_url, settings.llm_timeout_s
        )
    return OfflineLLM()
