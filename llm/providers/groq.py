"""Groq, on the user's own API key (OpenAI-compatible)."""

from llm.providers.base import ModelInfo, ProviderSpec


def _groq_model(entry: dict) -> ModelInfo | None:
    model_id = str(entry.get("id") or "")
    if not model_id:
        return None
    # Groq models support JSON mode and tools
    return ModelInfo(
        id=model_id,
        name=model_id,
        json_schema=True,
        tools=True,
    )


GROQ = ProviderSpec(
    id="groq",
    label="Groq",
    adapter="chat_completions",
    base_url="https://api.groq.com/openai/v1",
    key_label="Groq API key",
    key_url="https://console.groq.com/keys",
    pricing_url="https://groq.com/pricing",
    privacy="Transcripts and prompts are sent to Groq with your key.",
    model_filter=_groq_model,
    tagline="Direct Groq API (OpenAI-compatible).",
)