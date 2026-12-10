import threading
from functools import lru_cache
from typing import Protocol, runtime_checkable

from app.config import settings


class EmbeddingConfigError(RuntimeError):
    """Raised when the configured embedding provider cannot be initialized."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all text embedding backends."""

    provider_name: str
    model_id: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedProvider:
    """Local ONNX embedding provider backed by fastembed."""

    def __init__(self, model_name: str) -> None:
        self.provider_name = "fastembed"
        self.model_id = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_id)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        vectors = list(model.query_embed(text))
        return vectors[0].tolist()


class OpenAIEmbeddingProvider:
    """Optional OpenAI API embedding provider."""

    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small") -> None:
        if not api_key:
            raise EmbeddingConfigError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise EmbeddingConfigError(
                "Install the 'openai' optional dependency to use OpenAI embeddings."
            ) from exc
        self.provider_name = "openai"
        self.model_id = model_name
        self._client = OpenAI(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model_id, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbeddingProvider:
    """Optional Google Gemini API embedding provider."""

    def __init__(self, api_key: str, model_name: str = "text-embedding-004") -> None:
        if not api_key:
            raise EmbeddingConfigError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        try:
            from google import genai
        except ImportError as exc:
            raise EmbeddingConfigError(
                "Install the 'google-genai' optional dependency to use Gemini embeddings."
            ) from exc
        self.provider_name = "gemini"
        self.model_id = model_name
        self._client = genai.Client(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.models.embed_content(model=self.model_id, contents=texts)
        return [list(emb.values) for emb in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Return the singleton embedding provider defined in application settings."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "fastembed":
        return FastEmbedProvider(model_name=settings.embedding_model)
    if provider == "openai":
        model = settings.embedding_model
        if model == "BAAI/bge-small-en-v1.5":
            model = "text-embedding-3-small"
        return OpenAIEmbeddingProvider(api_key=settings.openai_api_key, model_name=model)
    if provider == "gemini":
        model = settings.embedding_model
        if model == "BAAI/bge-small-en-v1.5":
            model = "text-embedding-004"
        return GeminiEmbeddingProvider(api_key=settings.gemini_api_key, model_name=model)
    raise EmbeddingConfigError(f"Unsupported embedding provider: '{settings.embedding_provider}'.")
