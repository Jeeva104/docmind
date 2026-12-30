"""Base class, execution context, and schema definitions for agent tools."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.schemas.auth import AuthenticatedUser


@dataclass(slots=True)
class ToolContext:
    """Server-side verified execution context derived strictly from the user's JWT."""

    user: AuthenticatedUser
    retrieved_doc_ids: list[str] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ToolDeclaration:
    """Provider-agnostic JSON-schema tool declaration."""

    name: str
    description: str
    parameters: dict[str, Any]


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline simple $defs and strip Pydantic metadata keys unsupported by some LLM APIs."""
    defs = schema.get("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = node["$ref"].split("/")[-1]
                if ref_name in defs:
                    return _resolve(defs[ref_name])
            cleaned: dict[str, Any] = {}
            for key, value in node.items():
                if key in ("$defs", "title", "default"):
                    continue
                cleaned[key] = _resolve(value)
            return cleaned
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    resolved = _resolve(schema)
    if "type" not in resolved:
        resolved["type"] = "object"
    if "properties" not in resolved:
        resolved["properties"] = {}
    return resolved


class BaseTool(ABC):
    """Abstract base class for every DocMind agent tool."""

    name: str
    description: str
    args_schema: type[BaseModel]

    def to_declaration(self) -> ToolDeclaration:
        """Build a JSON-schema declaration from args_schema."""
        raw_schema = self.args_schema.model_json_schema()
        return ToolDeclaration(
            name=self.name,
            description=self.description,
            parameters=_clean_json_schema(raw_schema),
        )

    @abstractmethod
    async def run(
        self,
        args: BaseModel,
        context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Execute the tool with Pydantic-validated arguments and verified server context."""
