"""Flask app: upload/index annual reports, then ask cited questions."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from config import BASE_DIR, DATA_DIR, LLM_PROVIDER
from core.engine import AnswerEngine
from providers import PROVIDER_IDS, get_provider, provider_catalog

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

_engines: dict[tuple[str, str], AnswerEngine] = {}
_engine_lock = threading.Lock()
_index_lock = threading.Lock()


def _invalidate_doc(doc_id: str) -> None:
    with _engine_lock:
        for key in [k for k in _engines if k[0] == doc_id]:
            _engines.pop(key, None)


def _doc_dir(doc_id: str) -> Path:
    return DATA_DIR / doc_id


def _meta_path(doc_id: str) -> Path:
    return _doc_dir(doc_id) / "meta.json"


def _read_meta(doc_id: str) -> dict:
    with _meta_path(doc_id).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_meta(doc_id: str, meta: dict) -> None:
    tmp = _meta_path(doc_id).with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    tmp.replace(_meta_path(doc_id))


def _doc_output(doc_id: str) -> Path:
    return _doc_dir(doc_id) / "output"


def _run_pipeline_script(script: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / script), *args],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"{script} failed with exit code {result.returncode}"
            + (f":\n{detail[-4000:]}" if detail else "")
        )


def _index_document(doc_id: str, pdf_path: Path) -> None:
    try:
        meta = _read_meta(doc_id)
        meta.update(status="extracting", error=None)
        _write_meta(doc_id, meta)

        output_dir = _doc_output(doc_id)
        _run_pipeline_script(
            "main.py",
            str(pdf_path),
            str(output_dir),
            meta.get("name") or pdf_path.name,
        )
        summary_path = output_dir / "profile.json"
        if not summary_path.is_file():
            raise RuntimeError("main.py completed without writing profile.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        meta.update(status="indexing", pages=summary["pages"])
        _write_meta(doc_id, meta)

        _run_pipeline_script("run_tail.py", str(output_dir))
        index_meta_path = output_dir / "index" / "index_meta.json"
        if not index_meta_path.is_file():
            raise RuntimeError("run_tail.py completed without writing index_meta.json")
        index_meta = json.loads(index_meta_path.read_text(encoding="utf-8"))

        meta.update(
            status="ready",
            chunks=summary["chunks_filtered"],
            tables=summary["tables"],
            topics=summary["topics"],
            qna_pairs=(summary.get("qna") or {}).get("total_pairs", 0),
            indexing_llm_provider=(summary.get("qna") or {}).get("provider"),
            indexing_llm_model=(summary.get("qna") or {}).get("model"),
            indexing_llm_error=(summary.get("qna") or {}).get("provider_error"),
            index_backend=index_meta.get("backend"),
            index_counts=index_meta.get("counts", {}),
            error=None,
        )
        _write_meta(doc_id, meta)

        _invalidate_doc(doc_id)
    except Exception as exc:  # keep the job failure visible in the UI
        try:
            meta = _read_meta(doc_id)
        except Exception:
            meta = {"doc_id": doc_id}
        meta.update(status="error", error=str(exc))
        _write_meta(doc_id, meta)


def _load_chunks(doc_id: str) -> list[dict]:
    output = _doc_output(doc_id)
    filtered = output / "filtered_chunks.json"
    if filtered.exists():
        with filtered.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    # Backwards compatibility with documents indexed by the older chunker.
    with (_doc_dir(doc_id) / "chunks.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _get_engine(doc_id: str, provider_name: str) -> AnswerEngine:
    key = (doc_id, provider_name)
    with _engine_lock:
        if key not in _engines:
            index_dir = _doc_output(doc_id) / "index"
            _engines[key] = AnswerEngine(
                _load_chunks(doc_id),
                get_provider(provider_name),
                index_dir=str(index_dir) if index_dir.exists() else None,
            )
        return _engines[key]


@app.get("/")
def index():
    return render_template(
        "index.html",
        providers=provider_catalog(),
        default_provider=LLM_PROVIDER,
    )


@app.get("/api/providers")
def providers():
    return jsonify(
        {"providers": provider_catalog(), "default": LLM_PROVIDER}
    )


@app.get("/api/docs")
def list_docs():
    docs = []
    for folder in DATA_DIR.iterdir():
        if not folder.is_dir() or not (folder / "meta.json").exists():
            continue
        try:
            meta = _read_meta(folder.name)
        except Exception:
            continue
        docs.append(meta)
    docs.sort(key=lambda d: d.get("created", ""), reverse=True)
    return jsonify({"docs": docs})


@app.post("/api/upload")
def upload():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file supplied"}), 400
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    doc_id = uuid.uuid4().hex[:12]
    folder = _doc_dir(doc_id)
    folder.mkdir(parents=True, exist_ok=True)

    safe_name = secure_filename(file.filename) or "report.pdf"
    pdf_path = folder / "source.pdf"
    file.save(pdf_path)

    meta = {
        "doc_id": doc_id,
        "name": safe_name,
        "status": "queued",
        "created": datetime.now(timezone.utc).isoformat(),
        "pages": 0,
        "chunks": 0,
        "tables": 0,
        "topics": 0,
        "qna_pairs": 0,
        "indexing_llm_provider": LLM_PROVIDER,
        "indexing_llm_model": None,
        "indexing_llm_error": None,
        "index_backend": None,
        "index_counts": {},
        "error": None,
    }
    _write_meta(doc_id, meta)

    thread = threading.Thread(
        target=_index_document, args=(doc_id, pdf_path), daemon=True
    )
    thread.start()
    return jsonify({"doc": meta}), 202


@app.get("/api/docs/<doc_id>")
def doc_status(doc_id: str):
    if not _meta_path(doc_id).exists():
        return jsonify({"error": "Unknown document"}), 404
    return jsonify({"doc": _read_meta(doc_id)})


@app.delete("/api/docs/<doc_id>")
def delete_doc(doc_id: str):
    folder = _doc_dir(doc_id)
    if not folder.exists():
        return jsonify({"error": "Unknown document"}), 404
    _invalidate_doc(doc_id)
    shutil.rmtree(folder)
    return jsonify({"deleted": doc_id})


@app.get("/api/docs/<doc_id>/artifacts")
def doc_artifacts(doc_id: str):
    """Expose the Stage 1 / retrieval-layer artifacts for the showcase UI."""
    output = _doc_output(doc_id)
    if not output.exists():
        return jsonify({"error": "No artifacts for this document"}), 404

    index_meta = {}
    index_path = output / "index" / "index_meta.json"
    if index_path.exists():
        index_meta = json.loads(index_path.read_text(encoding="utf-8"))

    files = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": str(path.relative_to(output)),
                    "bytes": path.stat().st_size,
                }
            )

    taxonomy_path = output / "enterprise_nested_topics.json"
    taxonomy_summary = {}
    if taxonomy_path.exists():
        taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        taxonomy_summary = {
            "parents": [
                {
                    "name": parent.get("parent_category_name"),
                    "sub_categories": [
                        {
                            "name": sub.get("sub_category_name"),
                            "topics": len(sub.get("topics", [])),
                        }
                        for sub in parent.get("sub_categories", [])
                    ],
                }
                for parent in taxonomy.get("taxonomy", [])
            ]
        }

    return jsonify(
        {
            "doc_id": doc_id,
            "index": index_meta,
            "taxonomy": taxonomy_summary,
            "files": files,
        }
    )


@app.post("/api/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    doc_id = (payload.get("doc_id") or "").strip()
    question = (payload.get("question") or "").strip()
    provider_name = (payload.get("provider") or LLM_PROVIDER).strip().lower()

    if not doc_id or not question:
        return jsonify({"error": "doc_id and question are required"}), 400
    if provider_name not in PROVIDER_IDS:
        return jsonify({"error": f"Unknown provider '{provider_name}'"}), 400
    if not _meta_path(doc_id).exists():
        return jsonify({"error": "Unknown document"}), 404

    catalog = {item["id"]: item for item in provider_catalog()}
    if not catalog[provider_name]["configured"]:
        return jsonify(
            {"error": f"{catalog[provider_name]['label']} key is not configured in .env"}
        ), 400

    meta = _read_meta(doc_id)
    if meta.get("status") != "ready":
        return jsonify({"error": f"Document is not ready ({meta.get('status')})"}), 409

    try:
        engine = _get_engine(doc_id, provider_name)
        result = engine.answer(question)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    result["question"] = question
    result["doc_id"] = doc_id
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
