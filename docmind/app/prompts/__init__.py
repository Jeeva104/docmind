"""Loader for versioned system prompt files."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=32)
def load_prompt(prompts_dir: Path, filename: str) -> str:
    """Load a prompt template from disk and strip outer whitespace."""
    path = prompts_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()
