# Annual Report Knowledge Engine

A local-first web app for exploring long corporate annual reports. Upload a PDF,
ask a question, and get an answer with page references and excerpts from the
report.

The project is built around one rule: the PDF is processed locally with
PyMuPDF. The language model receives extracted text, not the original file.

## What it does

- Extracts report text and reconstructs financial tables, including borderless
  tables.
- Keeps page and section information with the extracted content.
- Builds a searchable index using BM25 and vector search, with a BM25 fallback.
- Answers questions using OpenAI, Google Gemini, or Anthropic.
- Checks answer citations against retrieved content and shows source excerpts.
  If there is no usable evidence, it responds: `Information not found in the
  provided document`.

## How it works

```text
PDF → PyMuPDF extraction → table-aware chunks → search index
                                              ↓
Question → relevant passages → selected model → cited answer
```

The Flask app provides the browser interface and JSON API. The command-line
scripts can also index a report and ask questions.

## Run locally

Use Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Add a key for the provider you want to use in `.env`, then start the app:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key
```

```bash
.venv/bin/python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), upload a report, and ask a
question. The UI lets you choose among providers with configured API keys.

To use another provider, set `LLM_PROVIDER` to `openai`, `gemini`, or
`anthropic` and add its corresponding API key. Keys stay on the server and
should never be committed.

## Indexing-time Q&A

Indexing can make additional model calls to generate Q&A retrieval hints. This
uses the provider selected in `.env` and may incur API costs. To skip it, set
`ENABLE_QNA_GENERATION=0` before starting the web app, or pass `--no-qna` to
the indexing script.

## Command line

Index a report:

```bash
.venv/bin/python scripts/index_pdf.py /path/to/report.pdf --id my-report
```

Skip indexing-time Q&A:

```bash
.venv/bin/python scripts/index_pdf.py /path/to/report.pdf --id my-report --no-qna
```

Ask a question about an indexed report:

```bash
.venv/bin/python scripts/ask.py my-report "What was revenue from operations?"
```

## Local data

Uploaded PDFs and generated indexes are stored under `data/docs/`. The `.env`
file and `data/` directory are excluded from Git. Bring your own report and API
key when running the project.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover table extraction, citation handling, provider configuration,
and indexing-time Q&A behavior.

## Limitations

- Scanned PDFs need OCR; OCR is not included.
- Unusual layouts, especially multi-column pages, can affect extraction and
  should be checked against the original report.
- Answers depend on the quality of the extracted text and retrieved passages.

## Main folders

- `core/` — PDF extraction, chunking, and answer generation
- `stage1/` — document processing and enrichment
- `retrieval_layer/` — index building and search
- `providers/` — OpenAI, Gemini, and Anthropic adapters
- `templates/`, `static/` — web interface
- `tests/` — automated tests
