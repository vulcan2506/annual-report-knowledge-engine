import unittest

from config import REFUSAL
from core.engine import AnswerEngine
from providers.base import LLMProvider


def _chunks():
    table = {
        "id": "doc_c00000",
        "type": "table",
        "section": "Consolidated Statement of Profit and Loss",
        "subsection": "",
        "page_start": 273,
        "page_end": 273,
        "header": [["", "", "2024", "2023"]],
        "rows": [["Revenue from operations", "2.18", "153,670", "146,767"]],
        "text": (
            "Consolidated Statement of Profit and Loss\n"
            "[Financial table | page 273]\n"
            "|  | 2024 | 2023\n"
            "Revenue from operations | 2.18 | 153,670 | 146,767"
        ),
    }
    note = {
        "id": "doc_c00001",
        "type": "text",
        "section": "Notes to the consolidated financial statements",
        "subsection": "",
        "page_start": 300,
        "page_end": 300,
        "text": "Revenue from operations is recognised when control of goods transfers.",
    }
    return [table, note]


class StubProvider(LLMProvider):
    name = "stub"
    model = "stub-1"

    def __init__(self, reply: str):
        self.reply = reply

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        return self.reply


class CitationContractTest(unittest.TestCase):
    question = "What was revenue from operations in FY2024?"

    def test_valid_citation_is_resolved(self) -> None:
        engine = AnswerEngine(
            _chunks(), StubProvider("Revenue from operations was 153,670. [[E1]]")
        )
        result = engine.answer(self.question)
        self.assertFalse(result["refused"])
        self.assertEqual(len(result["citations"]), 1)
        citation = result["citations"][0]
        self.assertEqual(citation["page"], 273)
        self.assertIn("153,670", citation["excerpt"])
        self.assertNotIn("[[E1]]", result["answer"])

    def test_missing_citation_refuses(self) -> None:
        engine = AnswerEngine(_chunks(), StubProvider("Revenue was 153,670."))
        result = engine.answer(self.question)
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["citations"], [])

    def test_unknown_citation_refuses(self) -> None:
        engine = AnswerEngine(_chunks(), StubProvider("Revenue was 153,670. [[E99]]"))
        result = engine.answer(self.question)
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer"], REFUSAL)

    def test_model_refusal_passthrough(self) -> None:
        engine = AnswerEngine(_chunks(), StubProvider(REFUSAL))
        result = engine.answer(self.question)
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer"], REFUSAL)

    def test_empty_question_refuses(self) -> None:
        engine = AnswerEngine(_chunks(), StubProvider("should not run"))
        result = engine.answer("   ")
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer"], REFUSAL)


if __name__ == "__main__":
    unittest.main()
