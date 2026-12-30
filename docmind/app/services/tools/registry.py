"""Tool registry handling registration, argument validation, timeouts, and safe error returns."""

import asyncio
from dataclasses import dataclass
import inspect
import logging
import time
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from app.services.tools.base import BaseTool, ToolContext, ToolDeclaration

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolExecutionResult:
    """Structured outcome of executing a tool call."""

    tool_name: str
    args: dict[str, Any]
    output: dict[str, Any]
    latency_ms: float
    success: bool

    def preview(self, max_chars: int = 300) -> str:
        """Return a concise single-line preview for API traces."""
        text = str(self.output)
        if len(text) <= max_chars:
            return text
        return f"{text[:max_chars - 3]}..."


class ToolRegistry:
    """Central registry for agent-callable tools."""

    def __init__(self, default_timeout_seconds: float = 30.0) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._default_timeout = default_timeout_seconds

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance by its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration for '{tool.name}'.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def declarations(self) -> list[ToolDeclaration]:
        return [tool.to_declaration() for tool in self._tools.values()]

    async def execute(
        self,
        name: str,
        raw_args: dict[str, Any] | None = None,
        *,
        context: ToolContext | None = None,
        timeout_seconds: float | None = None,
    ) -> ToolExecutionResult:
        """Validate args, run tool with timeout and verified context, and return a safe result."""
        started = time.perf_counter()
        args_dict = raw_args if isinstance(raw_args, dict) else {}
        tool = self._tools.get(name)

        if tool is None:
            latency = (time.perf_counter() - started) * 1000
            return ToolExecutionResult(
                tool_name=name,
                args=args_dict,
                output={"error": f"Unknown tool '{name}'. Available tools: {self.list_names()}"},
                latency_ms=round(latency, 2),
                success=False,
            )

        try:
            validated = tool.args_schema.model_validate(args_dict)
        except PydanticValidationError as exc:
            latency = (time.perf_counter() - started) * 1000
            return ToolExecutionResult(
                tool_name=name,
                args=args_dict,
                output={"error": f"Invalid arguments for '{name}': {exc.errors()}"},
                latency_ms=round(latency, 2),
                success=False,
            )

        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout
        accepts_context = "context" in inspect.signature(tool.run).parameters
        coro = tool.run(validated, context=context) if accepts_context else tool.run(validated)
        try:
            output = await asyncio.wait_for(coro, timeout=timeout)
            latency = (time.perf_counter() - started) * 1000
            return ToolExecutionResult(
                tool_name=name,
                args=validated.model_dump(),
                output=output,
                latency_ms=round(latency, 2),
                success=True,
            )
        except asyncio.TimeoutError:
            latency = (time.perf_counter() - started) * 1000
            logger.warning("Tool '%s' timed out after %.1fs", name, timeout)
            return ToolExecutionResult(
                tool_name=name,
                args=validated.model_dump(),
                output={"error": f"Tool '{name}' timed out after {timeout}s."},
                latency_ms=round(latency, 2),
                success=False,
            )
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            logger.exception("Tool '%s' execution failed", name)
            return ToolExecutionResult(
                tool_name=name,
                args=validated.model_dump(),
                output={"error": f"Tool '{name}' failed: {exc}"},
                latency_ms=round(latency, 2),
                success=False,
            )
