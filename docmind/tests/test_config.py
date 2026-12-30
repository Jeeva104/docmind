"""Unit tests for configuration and fail-fast GEMINI_API_KEY / JWT_SECRET validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_missing_gemini_api_key_fails_fast(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")
    with pytest.raises(ValidationError):
        Settings(_env_file=tmp_path / "nonexistent.env")


def test_placeholder_gemini_api_key_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=tmp_path / "nonexistent.env")


def test_missing_or_short_jwt_secret_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "valid-test-key")
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=tmp_path / "nonexistent.env")

    monkeypatch.setenv("JWT_SECRET", "short")
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(_env_file=tmp_path / "nonexistent.env")


def test_chunk_overlap_must_be_smaller_than_chunk_size(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "valid-test-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=tmp_path / "nonexistent.env", chunk_size=500, chunk_overlap=500)
