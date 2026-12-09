import tempfile
import unittest
from pathlib import Path

import pymupdf

from core.chunk import build_chunks
from core.extract import extract_document


def _synthetic_report(path: Path) -> None:
    """Create a borderless financial table with no ruling lines."""
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=300)
    page.insert_text((40, 40), "Consolidated Statement of Profit and Loss", fontsize=14)
    page.insert_text((40, 72), "Particulars", fontsize=10)
    page.insert_text((225, 72), "2024", fontsize=10)
    page.insert_text((325, 72), "2023", fontsize=10)

    rows = [
        ("Revenue from operations", "153,670", "146,767"),
        ("Other income, net", "4,711", "2,701"),
        ("Profit for the year", "26,248", "24,108"),
    ]
    y = 98
    for label, current, prior in rows:
        page.insert_text((40, y), label, fontsize=10)
        page.insert_text((225, y), current, fontsize=10)
        page.insert_text((325, y), prior, fontsize=10)
        y += 18
    doc.save(str(path))
    doc.close()


class ExtractionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pdf = Path(self.tmp.name) / "report.pdf"
        _synthetic_report(self.pdf)
        elements, pages = extract_document(str(self.pdf))
        self.pages = pages
        self.chunks = build_chunks(elements, "test")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_page_count(self) -> None:
        self.assertEqual(self.pages, 1)

    def test_borderless_table_is_reconstructed(self) -> None:
        tables = [c for c in self.chunks if c["type"] == "table"]
        self.assertTrue(tables, "expected at least one table chunk")

        rows = [row for table in tables for row in table["rows"]]
        self.assertIn(
            ["Revenue from operations", "153,670", "146,767"],
            rows,
            f"revenue row not reconstructed; got {rows}",
        )
        self.assertIn(
            ["Profit for the year", "26,248", "24,108"],
            rows,
            f"profit row not reconstructed; got {rows}",
        )

    def test_year_header_is_retained(self) -> None:
        tables = [c for c in self.chunks if c["type"] == "table"]
        header_text = " ".join(
            cell for table in tables for row in table["header"] for cell in row
        )
        self.assertIn("2024", header_text)
        self.assertIn("2023", header_text)

    def test_section_and_page_metadata(self) -> None:
        revenue = [
            c
            for c in self.chunks
            if any("Revenue from operations" in row for row in c.get("rows", []))
        ]
        self.assertTrue(revenue)
        chunk = revenue[0]
        self.assertEqual(chunk["page_start"], 1)
        self.assertEqual(chunk["section"], "Consolidated Statement of Profit and Loss")

    def test_table_chunks_keep_rows_together(self) -> None:
        for chunk in self.chunks:
            if chunk["type"] != "table":
                continue
            for row in chunk["rows"]:
                for cell in row:
                    if cell.strip():
                        self.assertIn(cell.strip(), chunk["text"])


if __name__ == "__main__":
    unittest.main()
