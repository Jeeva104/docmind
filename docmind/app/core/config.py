"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "DocMind"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # Gemini LLM
    gemini_api_key: str = Field(
        ...,
        description="Google Gemini API key. Must be provided via GEMINI_API_KEY.",
    )
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Vector Store (ChromaDB)
    chroma_persist_dir: Path = Path("data/chroma")
    chroma_collection_name: str = "docmind_chunks"

    # Ingestion & Chunking
    upload_dir: Path = Path("data/uploads")
    max_upload_size_mb: int = Field(default=20, ge=1, le=200)
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    # RAG & Memory
    rag_top_k: int = Field(default=5, ge=1, le=50)
    rag_score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    memory_max_turns: int = Field(default=6, ge=1, le=50)

    # Agent & Tools
    agent_max_iterations: int = Field(default=5, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)

    # Rate Limiting
    rate_limit_requests: int = Field(default=30, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Authentication (JWT)
    jwt_secret: str = Field(
        ...,
        description="HMAC signing secret for JWT tokens. Must be provided via JWT_SECRET.",
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=10080)

    # Prompts directory
    prompts_dir: Path = Path(__file__).resolve().parent.parent / "prompts"

    @field_validator("jwt_secret")
    @classmethod
    def validate_jwt_secret(cls, v: str) -> str:
        """Fail fast if JWT_SECRET is missing, placeholder, or too short."""
        cleaned = v.strip()
        if (
            not cleaned
            or cleaned in {"change_me_to_a_long_random_secret", "REPLACE_ME"}
            or len(cleaned) < 16
        ):
            raise ValueError(
                "JWT_SECRET is missing, placeholder, or shorter than 16 characters. "
                "Set a strong JWT_SECRET environment variable or add it to .env."
            )
        return cleaned

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_api_key(cls, v: str) -> str:
        """Fail fast if GEMINI_API_KEY is missing or empty."""
        cleaned = v.strip()
        if not cleaned or cleaned in {"your_gemini_api_key_here", "REPLACE_ME"}:
            raise ValueError(
                "GEMINI_API_KEY is missing or placeholder. "
                "Set a valid GEMINI_API_KEY environment variable or add it to .env."
            )
        return cleaned

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        """Ensure chunk overlap is strictly smaller than chunk size."""
        chunk_size = info.data.get("chunk_size", 800)
        if v >= chunk_size:
            raise ValueError(f"chunk_overlap ({v}) must be smaller than chunk_size ({chunk_size}).")
        return v

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories on disk."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance (fail fast on missing GEMINI_API_KEY)."""
    return Settings()
