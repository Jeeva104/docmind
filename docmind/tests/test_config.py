"""Unit tests for configuration and fail-fast GEMINI_API_KEY validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_missing_gemini_api_key_fails_fast(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=tmp_path / "nonexistent.env")


def test_placeholder_gemini_api_key_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=tmp_path / "nonexistent.env")


def test_chunk_overlap_must_be_smaller_than_chunk_size(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "valid-test-key")
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=tmp_path / "nonexistent.env", chunk_size=500, chunk_overlap=500)
