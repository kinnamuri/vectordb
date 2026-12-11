import genai_prices
from pydantic import BaseModel, ConfigDict

# Fallback per-1M-token USD prices for embedding models not yet in genai-prices snapshot.
_EMBEDDING_PRICE_PER_MTOK: dict[tuple[str, str], float] = {
    ("openai", "text-embedding-3-small"): 0.02,
    ("openai", "text-embedding-3-large"): 0.13,
    ("openai", "text-embedding-ada-002"): 0.10,
    ("google", "text-embedding-004"): 0.0,
    ("gemini", "text-embedding-004"): 0.0,
    ("google", "gemini-embedding-001"): 0.15,
    ("gemini", "gemini-embedding-001"): 0.15,
    ("cohere", "embed-english-v3.0"): 0.10,
    ("cohere", "embed-multilingual-v3.0"): 0.10,
}


class CostEstimate(BaseModel):
    """Computed USD cost breakdown for an LLM or embedding operation."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    priced: bool


def parse_model_identifier(model_id: str) -> tuple[str, str]:
    """Split `<provider>:<model_name>` into normalized `(provider, model_name)`."""
    raw = (model_id or "").strip()
    if ":" in raw:
        provider_raw, model_name = raw.split(":", 1)
        provider = provider_raw.strip().lower()
        if provider in ("google-gla", "google-vertex", "gemini"):
            provider = "google"
        return provider, model_name.strip()
    return "", raw


def estimate_llm_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
) -> CostEstimate:
    """Estimate USD cost for an LLM call using Pydantic's genai-prices database."""
    provider, model_name = parse_model_identifier(model_id)
    if not model_name or (input_tokens <= 0 and output_tokens <= 0):
        return CostEstimate(
            provider=provider,
            model=model_name or model_id,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            priced=False,
        )

    if provider in ("test", "function", ""):
        return CostEstimate(
            provider=provider or "local",
            model=model_name,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            priced=False,
        )

    try:
        calc = genai_prices.calc_price(
            genai_prices.Usage(
                input_tokens=max(0, int(input_tokens)),
                output_tokens=max(0, int(output_tokens)),
            ),
            model_ref=model_name,
            provider_id=provider,
        )
        return CostEstimate(
            provider=provider,
            model=model_name,
            input_cost_usd=float(calc.input_price),
            output_cost_usd=float(calc.output_price),
            total_cost_usd=float(calc.total_price),
            priced=True,
        )
    except Exception:
        return CostEstimate(
            provider=provider,
            model=model_name,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            priced=False,
        )


def estimate_approx_tokens(texts: list[str]) -> int:
    """Fast character-based token approximation (~4 chars/token) for embeddings."""
    total_chars = sum(len(text) for text in texts)
    if total_chars == 0:
        return 0
    return max(1, (total_chars + 3) // 4)


def estimate_embedding_cost(
    provider: str,
    model_id: str,
    approx_tokens: int,
) -> CostEstimate:
    """Estimate USD cost for embedding texts (local FastEmbed/fake models cost $0)."""
    norm_provider = (provider or "").strip().lower()
    if norm_provider == "gemini":
        norm_provider = "google"

    if norm_provider in ("fastembed", "ollama", "fake", "local", "") or approx_tokens <= 0:
        return CostEstimate(
            provider=norm_provider or "local",
            model=model_id,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            priced=True,
        )

    try:
        calc = genai_prices.calc_price(
            genai_prices.Usage(input_tokens=approx_tokens, output_tokens=0),
            model_ref=model_id,
            provider_id=norm_provider,
        )
        total = float(calc.total_price)
        return CostEstimate(
            provider=norm_provider,
            model=model_id,
            input_cost_usd=total,
            output_cost_usd=0.0,
            total_cost_usd=total,
            priced=True,
        )
    except Exception:
        rate_per_mtok = _EMBEDDING_PRICE_PER_MTOK.get((norm_provider, model_id))
        if rate_per_mtok is not None:
            total = (approx_tokens / 1_000_000.0) * rate_per_mtok
            return CostEstimate(
                provider=norm_provider,
                model=model_id,
                input_cost_usd=total,
                output_cost_usd=0.0,
                total_cost_usd=total,
                priced=True,
            )
        return CostEstimate(
            provider=norm_provider,
            model=model_id,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            priced=False,
        )
