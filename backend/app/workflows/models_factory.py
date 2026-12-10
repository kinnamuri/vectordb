from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider

from app.config import settings
from app.workflows.schemas import ProviderCatalogEntry, ProviderStatus


class WorkflowConfigError(RuntimeError):
    """Raised when an LLM provider or model cannot be initialized."""


_PROVIDER_CATALOG: dict[str, ProviderCatalogEntry] = {
    "openai": ProviderCatalogEntry(
        label="OpenAI",
        env_var="OPENAI_API_KEY",
        suggested_models=[
            "openai:gpt-4o-mini",
            "openai:gpt-4o",
            "openai:gpt-4.1-mini",
        ],
    ),
    "anthropic": ProviderCatalogEntry(
        label="Anthropic Claude",
        env_var="ANTHROPIC_API_KEY",
        suggested_models=[
            "anthropic:claude-3-5-haiku-latest",
            "anthropic:claude-3-5-sonnet-latest",
            "anthropic:claude-sonnet-4-0",
        ],
    ),
    "google": ProviderCatalogEntry(
        label="Google Gemini",
        env_var="GEMINI_API_KEY / GOOGLE_API_KEY",
        suggested_models=[
            "google:gemini-2.5-flash",
            "google:gemini-2.5-pro",
            "google:gemini-2.0-flash",
        ],
    ),
}


def _google_api_key() -> str:
    return settings.google_api_key or settings.gemini_api_key


def get_provider_statuses() -> list[ProviderStatus]:
    """Return configured status (boolean only) and suggested models for each LLM provider."""
    key_map = {
        "openai": bool(settings.openai_api_key.strip()),
        "anthropic": bool(settings.anthropic_api_key.strip()),
        "google": bool(_google_api_key().strip()),
    }
    statuses: list[ProviderStatus] = []
    for provider_id in ("openai", "anthropic", "google"):
        meta = _PROVIDER_CATALOG[provider_id]
        statuses.append(
            ProviderStatus(
                provider=provider_id,  # type: ignore[arg-type]
                label=meta.label,
                configured=key_map[provider_id],
                env_var=meta.env_var,
                suggested_models=list(meta.suggested_models),
            )
        )
    return statuses


def resolve_model(model_id: str) -> Model:
    """Resolve a `<provider>:<model_name>` string into a configured PydanticAI Model."""
    raw = model_id.strip()
    if ":" not in raw:
        raise WorkflowConfigError(
            f"Invalid model identifier '{model_id}'. Expected '<provider>:<model_name>'."
        )
    provider_raw, model_name = raw.split(":", 1)
    provider = provider_raw.strip().lower()
    model_name = model_name.strip()
    if not model_name:
        raise WorkflowConfigError(f"Missing model name in '{model_id}'.")

    if provider == "google-gla":
        provider = "google"

    if provider == "openai":
        api_key = settings.openai_api_key.strip()
        if not api_key:
            raise WorkflowConfigError(
                "OPENAI_API_KEY is not configured in backend environment or .env."
            )
        return OpenAIChatModel(model_name, provider=OpenAIProvider(api_key=api_key))

    if provider == "anthropic":
        api_key = settings.anthropic_api_key.strip()
        if not api_key:
            raise WorkflowConfigError(
                "ANTHROPIC_API_KEY is not configured in backend environment or .env."
            )
        return AnthropicModel(model_name, provider=AnthropicProvider(api_key=api_key))

    if provider == "google":
        api_key = _google_api_key().strip()
        if not api_key:
            raise WorkflowConfigError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is not configured in backend environment or .env."
            )
        return GoogleModel(model_name, provider=GoogleProvider(api_key=api_key))

    raise WorkflowConfigError(
        f"Unsupported model provider '{provider_raw}'. Supported: openai, anthropic, google."
    )
