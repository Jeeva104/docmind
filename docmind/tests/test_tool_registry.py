"""Unit tests for ToolRegistry validation, timeout, and error handling."""

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel, Field

from app.services.tools.base import BaseTool
from app.services.tools.calculator import CalculatorTool
from app.services.tools.datetime_tool import DateTimeTool
from app.services.tools.registry import ToolRegistry


class SlowArgs(BaseModel):
    delay: float = Field(default=1.0, gt=0)


class SlowTool(BaseTool):
    name = "slow_tool"
    description = "Sleeps for testing timeouts."
    args_schema = SlowArgs

    async def run(self, args: SlowArgs) -> dict[str, Any]:
        await asyncio.sleep(args.delay)
        return {"ok": True}


class FailingTool(BaseTool):
    name = "failing_tool"
    description = "Raises an unexpected error."
    args_schema = SlowArgs

    async def run(self, args: SlowArgs) -> dict[str, Any]:
        raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_registry_executes_valid_tool_and_generates_schema():
    registry = ToolRegistry(default_timeout_seconds=5.0)
    registry.register(CalculatorTool())
    registry.register(DateTimeTool())

    declarations = registry.declarations()
    names = [d.name for d in declarations]
    assert names == ["calculator", "get_current_datetime"]
    assert "expression" in declarations[0].parameters["properties"]

    res = await registry.execute("calculator", {"expression": "6 * 7"})
    assert res.success is True
    assert res.output["result"] == 42


@pytest.mark.asyncio
async def test_registry_handles_unknown_tool_and_invalid_args_safely():
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    unknown = await registry.execute("nonexistent", {})
    assert unknown.success is False
    assert "Unknown tool" in unknown.output["error"]

    invalid = await registry.execute("calculator", {"wrong_field": 123})
    assert invalid.success is False
    assert "Invalid arguments" in invalid.output["error"]


@pytest.mark.asyncio
async def test_registry_enforces_timeout_and_catches_exceptions():
    registry = ToolRegistry(default_timeout_seconds=0.05)
    registry.register(SlowTool())
    registry.register(FailingTool())

    timed_out = await registry.execute("slow_tool", {"delay": 0.5})
    assert timed_out.success is False
    assert "timed out" in timed_out.output["error"]

    failed = await registry.execute("failing_tool", {"delay": 0.01})
    assert failed.success is False
    assert "boom" in failed.output["error"]
