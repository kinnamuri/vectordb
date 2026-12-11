import importlib.util
import math
import threading
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx

from app.config import settings
from app.models import EmbeddingModelOption, EmbeddingProviderInfo

if TYPE_CHECKING:
    from app.db.base import VectorIndexStore

DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    "fastembed": "BAAI/bge-small-en-v1.5",
    "ollama": "nomic-embed-text",
    "openai": "text-embedding-3-small",
    "gemini": "text-embedding-004",
    "cohere": "embed-english-v3.0",
    "huggingface": "BAAI/bge-small-en-v1.5",
}


class EmbeddingConfigError(RuntimeError):
    """Raised when the configured embedding provider cannot be initialized."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all text embedding backends."""

    provider_name: str
    model_id: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def normalize_vectors(vectors: list[list[float]]) -> list[list[float]]:
    """L2-normalize embedding vectors in place-safe fashion."""
    normalized: list[list[float]] = []
    for vec in vectors:
        norm = math.sqrt(sum(val * val for val in vec))
        if norm == 0.0:
            normalized.append(list(vec))
        else:
            normalized.append([val / norm for val in vec])
    return normalized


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


class OllamaEmbeddingProvider:
    """Local Ollama embedding provider using the `/api/embed` HTTP API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "nomic-embed-text",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        clean_url = (base_url or "").strip().rstrip("/")
        if not clean_url:
            raise EmbeddingConfigError("OLLAMA_BASE_URL is required when provider=ollama.")
        self.provider_name = "ollama"
        self.model_id = model_name
        self._client = httpx.Client(base_url=clean_url, timeout=60.0, transport=transport)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.post(
                "/api/embed",
                json={"model": self.model_id, "input": texts},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingConfigError(
                f"Ollama embedding request failed for model '{self.model_id}': {exc}"
            ) from exc

        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise EmbeddingConfigError(
                f"Unexpected Ollama /api/embed response for model '{self.model_id}'."
            )
        return [[float(v) for v in vec] for vec in embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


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


class CohereEmbeddingProvider:
    """Optional Cohere API embedding provider."""

    def __init__(self, api_key: str, model_name: str = "embed-english-v3.0") -> None:
        if not api_key:
            raise EmbeddingConfigError("COHERE_API_KEY is required when provider=cohere.")
        try:
            import cohere
        except ImportError as exc:
            raise EmbeddingConfigError(
                "Install the 'cohere' optional dependency to use Cohere embeddings."
            ) from exc
        self.provider_name = "cohere"
        self.model_id = model_name
        self._client = cohere.ClientV2(api_key=api_key)

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embed(
            texts=texts,
            model=self.model_id,
            input_type=input_type,
            embedding_types=["float"],
        )
        vectors = getattr(response.embeddings, "float_", None) or []
        return [[float(v) for v in vec] for vec in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, input_type="search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], input_type="search_query")[0]


class HuggingFaceEmbeddingProvider:
    """Optional HuggingFace Inference API embedding provider."""

    def __init__(self, api_key: str, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        if not api_key:
            raise EmbeddingConfigError(
                "HUGGINGFACE_API_KEY is required when provider=huggingface."
            )
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise EmbeddingConfigError(
                "Install the 'huggingface-hub' optional dependency to use HuggingFace embeddings."
            ) from exc
        self.provider_name = "huggingface"
        self.model_id = model_name
        self._client = InferenceClient(token=api_key)

    @staticmethod
    def _coerce_vector(raw: Any) -> list[float]:
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not isinstance(raw, list) or not raw:
            raise EmbeddingConfigError("Empty feature extraction response from HuggingFace.")
        # Mean-pool 2D token embeddings [seq_len, dim] if returned instead of pooled 1D vector.
        if isinstance(raw[0], list):
            seq_len = len(raw)
            dim = len(raw[0])
            pooled = [sum(float(tok[i]) for tok in raw) / seq_len for i in range(dim)]
            return pooled
        return [float(v) for v in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [
            self._coerce_vector(self._client.feature_extraction(text, model=self.model_id))
            for text in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _resolve_provider_secret(provider_key: str) -> str:
    if provider_key == "ollama":
        return settings.ollama_base_url
    if provider_key == "openai":
        return settings.openai_api_key
    if provider_key == "gemini":
        return settings.gemini_api_key or settings.google_api_key
    if provider_key == "cohere":
        return settings.cohere_api_key
    if provider_key == "huggingface":
        return settings.huggingface_api_key
    return ""


@lru_cache(maxsize=16)
def _build_cached_provider(
    provider_key: str,
    model_name: str,
    credential_or_url: str,
) -> EmbeddingProvider:
    if provider_key == "fastembed":
        return FastEmbedProvider(model_name=model_name)
    if provider_key == "ollama":
        return OllamaEmbeddingProvider(base_url=credential_or_url, model_name=model_name)
    if provider_key == "openai":
        return OpenAIEmbeddingProvider(api_key=credential_or_url, model_name=model_name)
    if provider_key == "gemini":
        return GeminiEmbeddingProvider(api_key=credential_or_url, model_name=model_name)
    if provider_key == "cohere":
        return CohereEmbeddingProvider(api_key=credential_or_url, model_name=model_name)
    if provider_key == "huggingface":
        return HuggingFaceEmbeddingProvider(api_key=credential_or_url, model_name=model_name)
    raise EmbeddingConfigError(f"Unsupported embedding provider: '{provider_key}'.")


def resolve_embedding_provider(
    provider: str | None = None,
    model: str | None = None,
) -> EmbeddingProvider:
    """Resolve and cache an EmbeddingProvider for a given (provider, model) pair."""
    default_provider = settings.embedding_provider.strip().lower()
    provider_key = (provider or default_provider).strip().lower()
    if provider_key == "google":
        provider_key = "gemini"

    if provider_key not in DEFAULT_MODEL_BY_PROVIDER:
        raise EmbeddingConfigError(f"Unsupported embedding provider: '{provider_key}'.")

    requested_model = (model or "").strip()
    if requested_model:
        resolved_model = requested_model
    elif provider_key == default_provider:
        resolved_model = settings.embedding_model.strip() or DEFAULT_MODEL_BY_PROVIDER[provider_key]
        if (
            provider_key in ("openai", "gemini", "ollama", "cohere")
            and resolved_model == "BAAI/bge-small-en-v1.5"
        ):
            resolved_model = DEFAULT_MODEL_BY_PROVIDER[provider_key]
    else:
        resolved_model = DEFAULT_MODEL_BY_PROVIDER[provider_key]

    credential_or_url = _resolve_provider_secret(provider_key)
    return _build_cached_provider(provider_key, resolved_model, credential_or_url)


def get_embedding_provider() -> EmbeddingProvider:
    """Return the singleton embedding provider defined in application settings."""
    return resolve_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
    )


EmbedderResolver = Callable[[str | None, str | None], EmbeddingProvider]


def resolve_requested_embedder(
    provider: str | None,
    model: str | None,
    default_embedder: EmbeddingProvider,
    embedder_resolver: EmbedderResolver = resolve_embedding_provider,
) -> EmbeddingProvider:
    """Resolve a (provider, model) override, keeping `default_embedder` when matched."""
    req_provider = (provider or "").strip() or None
    req_model = (model or "").strip() or None

    if req_provider is None and req_model is None:
        return default_embedder

    provider_matches = req_provider is None or req_provider == default_embedder.provider_name
    model_matches = req_model is None or req_model == default_embedder.model_id
    if provider_matches and model_matches:
        return default_embedder

    return embedder_resolver(req_provider, req_model)


def resolve_collection_embedder(
    collection_name: str,
    store: "VectorIndexStore",
    default_embedder: EmbeddingProvider,
    embedder_resolver: EmbedderResolver = resolve_embedding_provider,
) -> EmbeddingProvider:
    """Resolve the EmbeddingProvider bound to `collection_name` or fall back to default."""
    col_info = store.get_collection_info(collection_name)
    return resolve_requested_embedder(
        provider=col_info.embedding_provider,
        model=col_info.embedding_model,
        default_embedder=default_embedder,
        embedder_resolver=embedder_resolver,
    )


def _fastembed_suggested_models() -> list[EmbeddingModelOption]:
    curated = [
        EmbeddingModelOption(
            model="BAAI/bge-small-en-v1.5",
            dimensions=384,
            description="Fast English general-purpose ONNX model (~130 MB)",
        ),
        EmbeddingModelOption(
            model="BAAI/bge-base-en-v1.5",
            dimensions=768,
            description="Higher-accuracy English ONNX model (~420 MB)",
        ),
        EmbeddingModelOption(
            model="sentence-transformers/all-MiniLM-L6-v2",
            dimensions=384,
            description="Lightweight 384-d sentence embedding model",
        ),
        EmbeddingModelOption(
            model="nomic-ai/nomic-embed-text-v1.5",
            dimensions=768,
            description="Long-context (8192 tokens) local ONNX embedding model",
        ),
    ]
    try:
        from fastembed import TextEmbedding

        by_name = {m["model"]: m for m in TextEmbedding.list_supported_models()}
        for opt in curated:
            info = by_name.get(opt.model)
            if info and info.get("dim"):
                opt.dimensions = int(info["dim"])
    except Exception:
        pass
    return curated


def list_embedding_providers() -> list[EmbeddingProviderInfo]:
    """Return all supported embedding providers, readiness flags, and suggested models."""
    has_openai = bool(settings.openai_api_key) and importlib.util.find_spec("openai") is not None
    has_gemini = bool(settings.gemini_api_key or settings.google_api_key) and (
        importlib.util.find_spec("google.genai") is not None
    )
    has_cohere = bool(settings.cohere_api_key) and importlib.util.find_spec("cohere") is not None
    has_hf = bool(settings.huggingface_api_key) and (
        importlib.util.find_spec("huggingface_hub") is not None
    )

    return [
        EmbeddingProviderInfo(
            provider="fastembed",
            label="FastEmbed (Local ONNX)",
            configured=True,
            default_model="BAAI/bge-small-en-v1.5",
            notes="Runs locally via ONNX Runtime with zero API keys.",
            suggested_models=_fastembed_suggested_models(),
        ),
        EmbeddingProviderInfo(
            provider="ollama",
            label="Ollama (Local HTTP)",
            configured=bool(settings.ollama_base_url),
            default_model="nomic-embed-text",
            notes=f"Calls local Ollama /api/embed at {settings.ollama_base_url}.",
            suggested_models=[
                EmbeddingModelOption(
                    model="nomic-embed-text",
                    dimensions=768,
                    description="Long-context local Ollama text embeddings",
                ),
                EmbeddingModelOption(
                    model="mxbai-embed-large",
                    dimensions=1024,
                    description="High-accuracy MixedBread 1024-d local embeddings",
                ),
                EmbeddingModelOption(
                    model="all-minilm",
                    dimensions=384,
                    description="Fast compact 384-d Ollama model",
                ),
            ],
        ),
        EmbeddingProviderInfo(
            provider="openai",
            label="OpenAI Embeddings",
            configured=has_openai,
            default_model="text-embedding-3-small",
            notes="Requires OPENAI_API_KEY and optional 'openai' package.",
            suggested_models=[
                EmbeddingModelOption(
                    model="text-embedding-3-small",
                    dimensions=1536,
                    description="Cost-efficient OpenAI v3 embedding model",
                ),
                EmbeddingModelOption(
                    model="text-embedding-3-large",
                    dimensions=3072,
                    description="Highest-accuracy OpenAI v3 embedding model",
                ),
            ],
        ),
        EmbeddingProviderInfo(
            provider="gemini",
            label="Google Gemini Embeddings",
            configured=has_gemini,
            default_model="text-embedding-004",
            notes="Requires GEMINI_API_KEY and optional 'google-genai' package.",
            suggested_models=[
                EmbeddingModelOption(
                    model="text-embedding-004",
                    dimensions=768,
                    description="Google Gemini 768-d embedding model",
                ),
                EmbeddingModelOption(
                    model="gemini-embedding-001",
                    dimensions=3072,
                    description="Latest Gemini embedding model",
                ),
            ],
        ),
        EmbeddingProviderInfo(
            provider="cohere",
            label="Cohere Embed",
            configured=has_cohere,
            default_model="embed-english-v3.0",
            notes="Requires COHERE_API_KEY and optional 'cohere' package.",
            suggested_models=[
                EmbeddingModelOption(
                    model="embed-english-v3.0",
                    dimensions=1024,
                    description="Cohere English v3 search embeddings",
                ),
                EmbeddingModelOption(
                    model="embed-multilingual-v3.0",
                    dimensions=1024,
                    description="Cohere 100+ language v3 embeddings",
                ),
            ],
        ),
        EmbeddingProviderInfo(
            provider="huggingface",
            label="HuggingFace Inference",
            configured=has_hf,
            default_model="BAAI/bge-small-en-v1.5",
            notes="Requires HUGGINGFACE_API_KEY and optional 'huggingface-hub' package.",
            suggested_models=[
                EmbeddingModelOption(
                    model="BAAI/bge-small-en-v1.5",
                    dimensions=384,
                    description="BGE small via HuggingFace Inference API",
                ),
                EmbeddingModelOption(
                    model="intfloat/e5-large-v2",
                    dimensions=1024,
                    description="E5 large v2 retrieval embeddings",
                ),
            ],
        ),
    ]
