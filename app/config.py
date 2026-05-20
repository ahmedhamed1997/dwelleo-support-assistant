import logging
import re
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

DEFAULT_GENERATIVE_MODEL = "gemini-2.0-flash"
# MODEL_NAME must be a generateContent model, not an embedding model.
_EMBEDDING_MODEL_PATTERN = re.compile(r"embedding|embed-", re.IGNORECASE)

# Retired or unavailable on current API — map to supported models.
_DEPRECATED_MODEL_ALIASES: dict[str, str] = {
    "gemini-embedding-001": DEFAULT_GENERATIVE_MODEL,
    "gemini-1.5-flash": DEFAULT_GENERATIVE_MODEL,
    "gemini-1.5-flash-latest": "gemini-flash-latest",
    "gemini-1.5-flash-8b": DEFAULT_GENERATIVE_MODEL,
    "gemini-1.5-pro": "gemini-2.5-pro",
    "gemini-1.5-pro-latest": "gemini-pro-latest",
    "gemini-pro": "gemini-pro-latest",
}

# Used when the configured model returns 404 from the API.
GENERATIVE_MODEL_FALLBACKS: tuple[str, ...] = (
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.0-flash-lite",
)


def normalize_generative_model(model_name: str) -> str:
    """Return a model id suitable for Gemini generateContent."""
    cleaned = model_name.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if not cleaned:
        return DEFAULT_GENERATIVE_MODEL
    if _EMBEDDING_MODEL_PATTERN.search(cleaned):
        logger.warning(
            "MODEL_NAME=%r is an embedding model; using %s for chat instead.",
            model_name,
            DEFAULT_GENERATIVE_MODEL,
        )
        return DEFAULT_GENERATIVE_MODEL
    alias = _DEPRECATED_MODEL_ALIASES.get(cleaned)
    if alias:
        logger.warning(
            "MODEL_NAME=%r is unavailable; using %s for chat instead.",
            model_name,
            alias,
        )
        return alias
    return cleaned


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(validation_alias="GEMINI_API_KEY")
    model_name: str = Field(
        default=DEFAULT_GENERATIVE_MODEL,
        validation_alias="MODEL_NAME",
    )

    @field_validator("model_name", mode="after")
    @classmethod
    def _validate_generative_model(cls, value: str) -> str:
        return normalize_generative_model(value)
    chroma_path: Path = Field(
        default=Path("data/chroma"),
        validation_alias="CHROMA_PATH",
    )
    top_k: int = Field(default=5, ge=1, validation_alias="TOP_K")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
