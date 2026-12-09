from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    chroma_path: str = "./data/chroma"
    default_collection: str = "documents"
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    max_upload_mb: int = 20
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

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


settings = AppSettings()
