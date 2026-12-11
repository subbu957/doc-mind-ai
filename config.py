"""Centralized configuration for DocuMind AI.

Loads settings from environment variables (and `.env` if present) using
`python-dotenv`, defines filesystem paths safely relative to the project root,
and configures structured application logging.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root directory (`documind-ai/`)
BASE_DIR: Path = Path(__file__).resolve().parent

# Load `.env` from the project root without overwriting already-set OS env vars
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _get_int_env(name: str, default: int) -> int:
    """Safely parse an integer environment variable with a fallback default."""
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return int(raw_value.strip())
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool) -> bool:
    """Safely parse a boolean environment variable with a fallback default."""
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    app_name: str = "DocuMind AI"
    app_subtitle: str = "Intelligent PDF Question Answering System"

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    vector_store_dir: Path = BASE_DIR / "data" / "vector_store"

    # API & Model settings
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    embedding_model_name: str = (
        os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2"
    )

    # Chunking & Retrieval settings
    chunk_size: int = _get_int_env("CHUNK_SIZE", 800)
    chunk_overlap: int = _get_int_env("CHUNK_OVERLAP", 150)
    top_k_results: int = _get_int_env("TOP_K_RESULTS", 4)

    # Upload validation & persistence
    max_file_size_mb: int = _get_int_env("MAX_FILE_SIZE_MB", 20)
    allowed_extensions: tuple[str, ...] = (".pdf",)
    persist_vector_store: bool = _get_bool_env("PERSIST_VECTOR_STORE", False)

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum allowed PDF size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def has_valid_api_key(self) -> bool:
        """Check if a non-placeholder Gemini API key appears configured."""
        placeholder_values = {
            "",
            "your_gemini_api_key_here",
            "your_api_key_here",
            "YOUR_GEMINI_API_KEY",
        }
        return self.gemini_api_key not in placeholder_values

    def ensure_directories(self) -> None:
        """Create required runtime data directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Create and return a fresh Settings instance reflecting current env vars."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=(
            os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        ),
        embedding_model_name=(
            os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2"
        ),
        chunk_size=_get_int_env("CHUNK_SIZE", 800),
        chunk_overlap=_get_int_env("CHUNK_OVERLAP", 150),
        top_k_results=_get_int_env("TOP_K_RESULTS", 4),
        max_file_size_mb=_get_int_env("MAX_FILE_SIZE_MB", 20),
        persist_vector_store=_get_bool_env("PERSIST_VECTOR_STORE", False),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


def configure_logging(level_name: str | None = None) -> logging.Logger:
    """Configure root logger once and return the DocuMind application logger."""
    resolved_level = getattr(logging, (level_name or "INFO").upper(), logging.INFO)
    logging.basicConfig(
        level=resolved_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("documind")


settings = get_settings()
