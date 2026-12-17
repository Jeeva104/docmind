"""Unit tests for safe AST calculator tool."""

import pytest

from app.services.tools.calculator import CalculatorArgs, CalculatorTool, safe_evaluate_expression


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("0.18 * 250000", 45000),
        ("(100 - 25) / 5", 15),
        ("2 ** 10", 1024),
        ("sqrt(144) + round(3.6)", 16),
        ("max(10, 20, 5)", 20),
    ],
)
def test_calculator_valid_expressions(expr, expected):
    assert safe_evaluate_expression(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "(1).__class__.__base__.__subclasses__()",
        "open('secret.txt').read()",
        "lambda x: x + 1",
        "[x for x in range(10)]",
        "2 ** 1000000",
        "10 ** 1001",
        "1e13 ** 11",
        "1 / 0",
        "__builtins__",
        "round(3.14, ndigits=1)",
    ],
)
def test_calculator_rejects_unsafe_expressions(malicious_expr):
    with pytest.raises(ValueError):
        safe_evaluate_expression(malicious_expr)


@pytest.mark.asyncio
async def test_calculator_tool_run():
    tool = CalculatorTool()
    res = await tool.run(CalculatorArgs(expression="0.18 * 500"))
    assert res["result"] == 90
