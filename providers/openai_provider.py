import os

from openai import OpenAI

from .base import LLMProvider


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str):
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = model
        self.client = OpenAI(api_key=key)

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        # Newer reasoning-style models use max_completion_tokens and only
        # accept the default temperature, so fall back gracefully.
        base = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=max_tokens,
        )
        try:
            resp = self.client.chat.completions.create(temperature=0, **base)
        except Exception:
            resp = self.client.chat.completions.create(**base)
        return (resp.choices[0].message.content or "").strip()
