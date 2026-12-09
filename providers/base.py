"""Provider-agnostic LLM interface.

Every concrete adapter takes a system prompt + user prompt and returns plain
text. The query engine never imports a vendor SDK directly, so switching
providers is a one-line .env change.
"""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int) -> str:
        """Return the model's text response."""
        raise NotImplementedError
