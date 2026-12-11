from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=(str(_BACKEND_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    chroma_path: str = "./data/chroma"
    vector_backend: str = "chroma"
    default_index_space: Literal["cosine", "l2", "ip"] = "cosine"
    workflows_db_path: str = "./data/workflows.sqlite3"
    observability_db_path: str = "./data/observability.sqlite3"
    default_collection: str = "documents"
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    google_api_key: str = ""
    cohere_api_key: str = ""
    huggingface_api_key: str = ""
    default_llm_model: str = "openai:gpt-4o-mini"
    max_upload_mb: int = 20
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    log_level: str = "INFO"
    log_format: str = "json"
    logfire_token: str = ""
    logfire_console: bool = False
    otel_service_name: str = "vectorvault"
    otel_exporter_otlp_endpoint: str = ""
    observability_include_content: bool = True
    observability_retention_limit: int = 5000

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_chroma_path(self) -> Path:
        path = Path(self.chroma_path)
        if not path.is_absolute():
            # Resolve relative to backend/ root rather than arbitrary cwd
            backend_root = Path(__file__).resolve().parent.parent
            path = backend_root / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_workflows_db_path(self) -> Path:
        path = Path(self.workflows_db_path)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parent.parent
            path = backend_root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_observability_db_path(self) -> Path:
        path = Path(self.observability_db_path)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parent.parent
            path = backend_root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


settings = AppSettings()
