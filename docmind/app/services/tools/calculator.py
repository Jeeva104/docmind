"""Safe AST-based mathematical expression evaluator tool (no eval())."""

import ast
import math
import operator
from typing import Any, Callable

from pydantic import BaseModel, Field

from app.services.tools.base import BaseTool, ToolContext

_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_DEPTH = 30
_MAX_EXPONENT = 1000.0
_MAX_POW_BASE = 1e12

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_evaluate_expression(expression: str) -> float | int:
    """Safely evaluate an arithmetic expression via Python's AST without eval()."""
    expr = expression.strip()
    if not expr:
        raise ValueError("Expression cannot be empty.")
    if len(expr) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds maximum length of {_MAX_EXPRESSION_LENGTH} characters.")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax: {exc.msg}") from exc

    return _eval_node(tree.body, depth=0)


def _eval_node(node: ast.AST, depth: int) -> float | int:
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting depth exceeds safe limit.")

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Identifier '{node.id}' is not allowed.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unary operator '{type(node.op).__name__}' is not allowed.")
        return op_fn(_eval_node(node.operand, depth + 1))

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)

        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT or (abs(left) > _MAX_POW_BASE and abs(right) > 10):
                raise ValueError("Exponent or base too large for safe evaluation.")
            result = left**right
            if isinstance(result, complex):
                raise ValueError("Complex numbers are not supported.")
            return result

        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Binary operator '{type(node.op).__name__}' is not allowed.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct calls to whitelisted math functions are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in math expressions.")
        fn = _SAFE_FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function '{node.func.id}' is not allowed.")
        evaluated_args = [_eval_node(arg, depth + 1) for arg in node.args]
        if not evaluated_args:
            raise ValueError(f"Function '{node.func.id}' requires at least one argument.")
        return fn(*evaluated_args)

    raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


class CalculatorArgs(BaseModel):
    """Arguments for the calculator tool."""

    expression: str = Field(
        ...,
        description="Arithmetic expression to evaluate, e.g. '0.18 * 125000' or 'sqrt(144) + 10'.",
    )


class CalculatorTool(BaseTool):
    """Safe arithmetic calculator using AST evaluation."""

    name = "calculator"
    description = (
        "Safely evaluate arithmetic and mathematical expressions (e.g. percentages, ratios, totals). "
        "Supports +, -, *, /, //, %, **, sqrt, abs, round, min, max, log, log10, exp, floor, ceil, pi, e."
    )
    args_schema = CalculatorArgs

    async def run(self, args: CalculatorArgs, context: ToolContext | None = None) -> dict[str, Any]:
        value = safe_evaluate_expression(args.expression)
        if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
            formatted: int | float = int(value)
        elif isinstance(value, float):
            formatted = round(value, 8)
        else:
            formatted = value
        return {"expression": args.expression, "result": formatted}
