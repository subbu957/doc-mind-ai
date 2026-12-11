"""Phase 1 setup verification tests for DocuMind AI."""

from __future__ import annotations

import importlib
from pathlib import Path

from config import BASE_DIR, Settings, get_settings


def test_project_structure_exists() -> None:
    """Verify required directories and core files exist."""
    expected_paths = [
        BASE_DIR / "app.py",
        BASE_DIR / "config.py",
        BASE_DIR / "requirements.txt",
        BASE_DIR / ".env.example",
        BASE_DIR / ".gitignore",
        BASE_DIR / "README.md",
        BASE_DIR / "src" / "__init__.py",
        BASE_DIR / "src" / "pdf_processor.py",
        BASE_DIR / "src" / "text_chunker.py",
        BASE_DIR / "src" / "embeddings.py",
        BASE_DIR / "src" / "vector_store.py",
        BASE_DIR / "src" / "rag_pipeline.py",
        BASE_DIR / "src" / "llm_service.py",
        BASE_DIR / "src" / "document_manager.py",
        BASE_DIR / "data" / ".gitkeep",
        BASE_DIR / "data" / "uploads",
        BASE_DIR / "data" / "vector_store",
        BASE_DIR / "assets" / "style.css",
        BASE_DIR / "Dockerfile",
        BASE_DIR / "render.yaml",
    ]
    for path in expected_paths:
        assert path.exists(), f"Missing expected project path: {path}"


def test_src_modules_import_cleanly() -> None:
    """Ensure all modular src skeletons import without errors."""
    modules = [
        "src.pdf_processor",
        "src.text_chunker",
        "src.embeddings",
        "src.vector_store",
        "src.rag_pipeline",
        "src.llm_service",
        "src.document_manager",
    ]
    for module_name in modules:
        imported = importlib.import_module(module_name)
        assert imported is not None


def test_core_dependencies_import_cleanly() -> None:
    """Ensure all required third-party packages are installed and importable."""
    dependencies = [
        "streamlit",
        "pypdf",
        "langchain",
        "langchain_text_splitters",
        "sentence_transformers",
        "faiss",
        "google.genai",
        "dotenv",
    ]
    for dep in dependencies:
        imported = importlib.import_module(dep)
        assert imported is not None


def test_settings_defaults_and_api_key_validation(monkeypatch) -> None:
    """Verify Settings defaults and placeholder API key detection."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("CHUNK_OVERLAP", "150")
    loaded = get_settings()
    assert isinstance(loaded, Settings)
    assert loaded.has_valid_api_key is False
    assert loaded.chunk_size == 800
    assert loaded.chunk_overlap == 150
    assert loaded.top_k_results == 4
    assert loaded.max_file_size_bytes == 20 * 1024 * 1024

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-value-123")
    monkeypatch.delenv("PERSIST_VECTOR_STORE", raising=False)
    loaded_with_key = get_settings()
    assert loaded_with_key.has_valid_api_key is True
    assert loaded_with_key.persist_vector_store is False

    monkeypatch.setenv("PERSIST_VECTOR_STORE", "true")
    assert get_settings().persist_vector_store is True


def test_ensure_directories_creates_runtime_folders(tmp_path: Path) -> None:
    """Verify ensure_directories creates missing data subdirectories."""
    custom_settings = Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        vector_store_dir=tmp_path / "data" / "vector_store",
    )
    custom_settings.ensure_directories()
    assert custom_settings.data_dir.is_dir()
    assert custom_settings.uploads_dir.is_dir()
    assert custom_settings.vector_store_dir.is_dir()
