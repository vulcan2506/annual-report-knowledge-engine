import os

from config import LLM_PROVIDER, MODEL_BY_PROVIDER

from .anthropic_provider import AnthropicProvider
from .base import LLMProvider
from .gemini_provider import GeminiProvider
from .openai_provider import OpenAIProvider

_REGISTRY = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
}

_META = {
    "gemini": {"label": "Google Gemini", "key_env": "GEMINI_API_KEY"},
    "openai": {"label": "OpenAI", "key_env": "OPENAI_API_KEY"},
    "anthropic": {"label": "Anthropic", "key_env": "ANTHROPIC_API_KEY"},
}

PROVIDER_IDS = tuple(_REGISTRY)


def provider_catalog() -> list[dict]:
    """Providers selectable from the UI, with their .env-configured model."""
    return [
        {
            "id": key,
            "label": _META[key]["label"],
            "model": MODEL_BY_PROVIDER[key],
            "configured": bool(os.getenv(_META[key]["key_env"])),
        }
        for key in _REGISTRY
    ]


def get_provider(name: str | None = None) -> LLMProvider:
    key = (name or LLM_PROVIDER).strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown provider '{key}'. Choose one of: {', '.join(_REGISTRY)}"
        )
    return _REGISTRY[key](MODEL_BY_PROVIDER[key])
