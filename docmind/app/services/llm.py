"""LLM provider interface and Google Gemini implementation via google-genai SDK."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import logging
from typing import Any, Literal

from app.core.exceptions import ExternalServiceError
from app.services.tools.base import ToolDeclaration

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolCallRequest:
    """Normalized function call emitted by an LLM."""

    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolCallResult:
    """Normalized tool execution result sent back to the LLM."""

    call_id: str
    name: str
    output: dict[str, Any]


@dataclass(slots=True)
class LLMMessage:
    """Provider-agnostic chat message."""

    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    tool_results: list[ToolCallResult] = field(default_factory=list)
    raw_content: Any = None


@dataclass(slots=True)
class LLMResponse:
    """Normalized response from a tool-capable LLM call."""

    text: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    raw_assistant_content: Any = None


class LLMProvider(ABC):
    """Abstract interface for chat/completion LLMs (Gemini, OpenAI, Claude, etc.)."""

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a single text completion."""

    @abstractmethod
    async def stream(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield text chunks as they are generated."""

    @abstractmethod
    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDeclaration],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Generate either tool calls or a final text response."""


class GeminiLLMProvider(LLMProvider):
    """Google Gemini LLM implementation using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        default_temperature: float = 0.2,
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._default_temperature = default_temperature

    def _to_genai_contents(self, messages: list[LLMMessage]) -> list[Any]:
        from google.genai import types

        contents: list[types.Content] = []
        for msg in messages:
            if msg.raw_content is not None:
                contents.append(msg.raw_content)
                continue

            if msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.content or "")],
                    )
                )
            elif msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for call in msg.tool_calls:
                    parts.append(
                        types.Part.from_function_call(
                            name=call.name,
                            args=call.args,
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                parts = [
                    types.Part.from_function_response(
                        name=res.name,
                        response=res.output,
                    )
                    for res in msg.tool_results
                ]
                if parts:
                    contents.append(types.Content(role="user", parts=parts))
        return contents

    def _to_genai_tools(self, tools: list[ToolDeclaration]) -> list[Any]:
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=declarations)] if declarations else []

    def _build_config(
        self,
        system_prompt: str | None,
        temperature: float | None,
        tools: list[ToolDeclaration] | None = None,
    ) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "temperature": self._default_temperature if temperature is None else temperature,
        }
        if system_prompt:
            kwargs["system_instruction"] = system_prompt
        if tools:
            kwargs["tools"] = self._to_genai_tools(tools)
            kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        return types.GenerateContentConfig(**kwargs)

    async def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> str:
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=self._to_genai_contents(messages),
                config=self._build_config(system_prompt, temperature),
            )
            return (response.text or "").strip()
        except Exception as exc:
            logger.exception("Gemini generate failed")
            raise ExternalServiceError(f"LLM generation failed: {exc}") from exc

    async def stream(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        try:
            stream_iter = await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=self._to_genai_contents(messages),
                config=self._build_config(system_prompt, temperature),
            )
            async for chunk in stream_iter:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except Exception as exc:
            logger.exception("Gemini stream failed")
            raise ExternalServiceError(f"LLM streaming failed: {exc}") from exc

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDeclaration],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=self._to_genai_contents(messages),
                config=self._build_config(system_prompt, temperature, tools=tools),
            )
        except Exception as exc:
            logger.exception("Gemini generate_with_tools failed")
            raise ExternalServiceError(f"LLM tool-calling failed: {exc}") from exc

        raw_content = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            raw_content = getattr(candidates[0], "content", None)

        tool_calls: list[ToolCallRequest] = []
        raw_calls = getattr(response, "function_calls", None) or []
        for idx, fc in enumerate(raw_calls):
            call_id = getattr(fc, "id", None) or f"call_{idx}_{fc.name}"
            args = dict(fc.args) if getattr(fc, "args", None) else {}
            tool_calls.append(ToolCallRequest(id=call_id, name=fc.name, args=args))

        text = getattr(response, "text", None)
        return LLMResponse(
            text=text.strip() if text else None,
            tool_calls=tool_calls,
            raw_assistant_content=raw_content,
        )
