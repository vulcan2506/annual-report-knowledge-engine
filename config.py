"""Central configuration. Everything provider-related is driven by .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data" / "docs"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Selected provider: gemini | openai | anthropic
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

MODEL_BY_PROVIDER = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-5.4-nano"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
}

TOP_K = int(os.getenv("TOP_K", "8"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "900"))

# Hard contract used by the answer engine.
REFUSAL = "Information not found in the provided document"
