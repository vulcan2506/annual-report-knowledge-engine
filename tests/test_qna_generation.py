import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from stage1.qna import generate_qna


class QNAGenerationTest(unittest.TestCase):
    def test_uses_selected_answer_provider_and_length_based_pair_budget(self) -> None:
        class RecordingProvider:
            name = "openai"
            model = "test-model"

            def __init__(self) -> None:
                self.prompts: list[str] = []

            def complete(self, system: str, user: str, max_tokens: int) -> str:
                self.prompts.append(user)
                return json.dumps(
                    [
                        {
                            "q": f"How does this relate? {index}",
                            "a": "The report explains the relationship in context.",
                        }
                        for index in range(3)
                    ]
                )

        provider = RecordingProvider()
        chunks = [
            {"chunk_id": "short", "text": " ".join(["fact"] * 19), "qna": []},
            {"chunk_id": "one", "text": " ".join(["fact"] * 20), "qna": []},
            {"chunk_id": "two", "text": " ".join(["fact"] * 80), "qna": []},
            {"chunk_id": "three", "text": " ".join(["fact"] * 160), "qna": []},
        ]
        catalog = [{"id": "openai", "label": "OpenAI", "configured": True}]

        with tempfile.TemporaryDirectory() as temp:
            with (
                patch("providers.provider_catalog", return_value=catalog),
                patch("providers.get_provider", return_value=provider),
            ):
                result = generate_qna(
                    chunks,
                    output_dir=Path(temp),
                    provider_name="openai",
                )

        self.assertEqual(result["provider"], "openai")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(result["generated"], 3)
        self.assertEqual(result["total_pairs"], 6)
        self.assertEqual([len(chunk["qna"]) for chunk in chunks], [0, 1, 2, 3])
        self.assertEqual(
            {
                int(re.search(r"generate (\d+) Q&A pairs", prompt).group(1))
                for prompt in provider.prompts
            },
            {1, 2, 3},
        )
        self.assertTrue(all("2-3 sentences" in prompt for prompt in provider.prompts))

    def test_retries_unparseable_chunks_once(self) -> None:
        provider = SimpleNamespace(
            name="gemini",
            model="test-model",
            complete=Mock(
                side_effect=[
                    "not JSON",
                    json.dumps(
                        [{"q": "Why was it disclosed?", "a": "The report explains why."}]
                    ),
                ]
            ),
        )
        chunk = {"chunk_id": "retry", "text": " ".join(["fact"] * 40), "qna": []}
        catalog = [{"id": "gemini", "label": "Google Gemini", "configured": True}]

        with tempfile.TemporaryDirectory() as temp:
            with (
                patch("providers.provider_catalog", return_value=catalog),
                patch("providers.get_provider", return_value=provider),
            ):
                result = generate_qna(
                    [chunk], output_dir=Path(temp), provider_name="gemini"
                )

        self.assertEqual(provider.complete.call_count, 2)
        self.assertEqual(result["generated"], 1)
        self.assertEqual(chunk["qna"][0]["q"], "Why was it disclosed?")

    def test_unconfigured_answer_provider_does_not_create_fallback_pairs(self) -> None:
        chunk = {"chunk_id": "missing", "text": " ".join(["fact"] * 40), "qna": []}
        catalog = [{"id": "anthropic", "label": "Anthropic", "configured": False}]

        with tempfile.TemporaryDirectory() as temp:
            with (
                patch("providers.provider_catalog", return_value=catalog),
                patch("providers.get_provider", return_value=SimpleNamespace(name="anthropic")),
            ):
                result = generate_qna(
                    [chunk], output_dir=Path(temp), provider_name="anthropic"
                )

        self.assertEqual(chunk["qna"], [])
        self.assertEqual(result["total_pairs"], 0)
        self.assertIn("Anthropic key is not configured", result["provider_error"])

    def test_generated_pairs_are_reused_from_versioned_cache(self) -> None:
        provider = SimpleNamespace(
            name="openai",
            model="test-model",
            complete=Mock(
                return_value=json.dumps(
                    [{"q": "What is reported?", "a": "The report gives this fact."}]
                )
            ),
        )
        catalog = [{"id": "openai", "label": "OpenAI", "configured": True}]
        first_chunk = {"chunk_id": "cached", "text": " ".join(["fact"] * 40), "qna": []}
        second_chunk = {"chunk_id": "cached", "text": " ".join(["fact"] * 40), "qna": []}

        with tempfile.TemporaryDirectory() as temp:
            with (
                patch("providers.provider_catalog", return_value=catalog),
                patch("providers.get_provider", return_value=provider),
            ):
                generate_qna(
                    [first_chunk], output_dir=Path(temp), provider_name="openai"
                )
            with (
                patch("providers.provider_catalog", return_value=catalog),
                patch("providers.get_provider", side_effect=AssertionError("cache miss")),
            ):
                result = generate_qna([second_chunk], output_dir=Path(temp))

        self.assertEqual(result["cached"], 1)
        self.assertEqual(result["total_pairs"], 1)
        self.assertEqual(provider.complete.call_count, 1)


if __name__ == "__main__":
    unittest.main()
