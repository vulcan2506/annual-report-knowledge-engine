import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import app
import main


class ProcessingScriptsTest(unittest.TestCase):
    def test_main_disables_indexing_qna(self):
        with patch("main.process_pdf", return_value={}) as process_pdf:
            main.process("report.pdf", "output", "report.pdf")

        process_pdf.assert_called_once_with(
            "report.pdf",
            "output",
            source_doc="report.pdf",
            use_keybert=True,
            enable_qna=False,
        )

    def test_upload_pipeline_runs_main_then_run_tail(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "output"
            index_dir = output_dir / "index"
            index_dir.mkdir(parents=True)
            (output_dir / "profile.json").write_text(
                json.dumps(
                    {
                        "pages": 2,
                        "chunks_filtered": 3,
                        "tables": 1,
                        "topics": 2,
                    }
                ),
                encoding="utf-8",
            )
            (index_dir / "index_meta.json").write_text(
                json.dumps({"backend": "bm25", "counts": {}}),
                encoding="utf-8",
            )
            meta = {"name": "report.pdf"}

            with (
                patch("app._read_meta", return_value=meta),
                patch("app._doc_output", return_value=output_dir),
                patch("app._write_meta"),
                patch("app._invalidate_doc"),
                patch("app._run_pipeline_script") as run_script,
            ):
                app._index_document("doc-id", Path(temp_dir) / "source.pdf")

        self.assertEqual(
            run_script.call_args_list,
            [
                call(
                    "main.py",
                    str(Path(temp_dir) / "source.pdf"),
                    str(output_dir),
                    "report.pdf",
                ),
                call("run_tail.py", str(output_dir)),
            ],
        )
        self.assertEqual(meta["status"], "ready")


if __name__ == "__main__":
    unittest.main()
