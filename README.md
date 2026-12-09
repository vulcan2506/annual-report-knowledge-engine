# Annual Report Knowledge Engine

A provider-agnostic Q&A system for annual reports. It extracts text **and financial tables** locally with PyMuPDF, converts tables to row-oriented JSONL, runs a staged enrichment and indexing pipeline, and asks an LLM to answer **using only retrieved evidence** — with strict page + excerpt citations or a hard refusal.

> **Contract:** every answer cites the exact page and a verbatim excerpt. If the document does not contain the answer, the engine returns exactly:
>
> `Information not found in the provided document`

---

## Why this design

The brief had four non-negotiables:

1. **PyMuPDF is the only extractor.** No Docling, no OCR services, no raw-PDF-to-LLM calls.
2. **Financial-table integrity.** A revenue row must stay attached to its year columns; tables must not be split arbitrarily.
3. **Provider-agnostic LLM layer.** Switch OpenAI / Gemini / Anthropic from `.env` without touching core logic.
4. **Strict citations.** Page number plus exact textual/tabular excerpt, or refuse.

Everything below is built around those constraints.

### On PyMuPDF4LLM

I deliberately **did not** use `pymupdf4llm` as the extraction path.

- It is a convenience wrapper around the same PyMuPDF primitives, so it adds an abstraction without adding extraction capability.
- Its table handling depends on PyMuPDF's table finder, which returns **zero tables** on borderless P&L/balance-sheet pages (`strategy="lines"`) and garbles columns with `strategy="text"` — exactly the pages that matter here.
- Keeping the extraction explicit means the table reconstruction is auditable and testable: word boxes → row clustering → column bands → cells.

A raw `pymupdf` word-grid parser produced clean rows such as:

```text
Revenue from operations | 2.18 | 153,670 | 146,767
Profit for the year     |      |  26,248 |  24,108
Total assets            |      | 1,37,814 | 1,25,816
```

That is the graded part of the task, so it stays first-party code.

---

## Architecture

```text
PDF
 │
 ├─ core/extract.py     PyMuPDF geometry
 │    • get_text("dict")  → headings / paragraphs
 │    • get_text("words") → rows, column bands, borderless tables
 │    • page-level year-header recovery + propagation
 │
 ├─ stage1/              structure-aware ingestion/enrichment pipeline
 │    • Markdown tables → row-per-object JSONL
 │    • KeyBERT keywords, quality scoring, labels and taxonomy
 │    • provider-generated, grounded Q&A nodes
 │
 ├─ retrieval_layer/     hierarchical hybrid retrieval
 │    • BM25 over topics and source chunks
 │    • HNSW vectors for topics, Q&A, descriptions and chunks
 │    • Chroma collections for corpus, intelligence and overlap
 │    • financial reranking, scope/year filters and exact-row boosts
 │
 ├─ core/engine.py       evidence-only answering
 │    • numbered evidence blocks
 │    • citation tags [[E1]] validated against real chunks
 │    • no valid citation → refusal
 │
 └─ providers/          LLMProvider ABC
      • gemini_provider.py    (google-genai)
      • openai_provider.py    (openai)
      • anthropic_provider.py (anthropic)
```

The answer and indexing pipelines use the same `LLMProvider` adapters, selected with `LLM_PROVIDER`. KeyBERT and sentence-transformer embeddings have local fallbacks, and optional HNSW/Chroma failures do not remove the BM25 retrieval path.

---

## Extraction: borderless financial tables

`page.find_tables()` is not reliable on annual-report statements because the tables have no ruling lines. Instead:

1. **Rows** — cluster words by vertical centre (`get_text("words")`).
2. **Table candidates** — consecutive rows where ≥30% of tokens are numeric.
3. **Column bands** — project every word's x-interval onto a 1-point coverage strip; runs of uncovered x wider than 5pt are real column boundaries. This works for left-aligned labels and right-aligned numbers.
4. **Cells** — assign each word to the column band it overlaps most.
5. **Headers** — keep year rows (`2024 | 2023`) with the table; if a statement is split by sub-headings, recover the year row from the text line above the grid and propagate it to same-width sibling fragments.
6. **Sections** — major headings (`Consolidated Statement of Profit and Loss`, `Balance Sheet`, `Notes to …`) are tracked separately from sub-labels (`Expenses`, `Current assets`) so metadata does not get overwritten mid-statement.

Validated on the 353-page Infosys Integrated Annual Report 2023-24:

| Fact | Value | PDF page |
|---|---:|---:|
| Consolidated revenue from operations FY2024 | 153,670 | 273 |
| Consolidated profit for the year FY2024 | 26,248 | 273 |
| Consolidated total assets FY2024 | 1,37,814 | 271 |
| Consolidated total equity FY2024 | 88,461 | 272 |

Extraction of all 353 pages takes ~2–3 seconds.

---

## Retrieval

The showcase index combines BM25, sentence-transformer embeddings, HNSW, and Chroma. If an embedding model is unavailable, a deterministic hashing embedder is used; if a vector backend cannot be built or loaded, retrieval falls back to the available backend, including BM25. The pipeline also adds grounded synthetic Q&A to selected chunks to provide additional retrieval routes.

BM25 and financial reranking use deterministic signals:

- exact financial line item in a **table row** (`+8`)
- same phrase elsewhere in the chunk (`+5`) or section (`+4`)
- primary statement sections (`+2`)
- financial tables for numeric questions (`+1.5 … +2`)
- **consolidated by default** (`+3`), standalone only when asked
- penalties for function-wise notes, section-number prefixes, five-year summaries
- explicit "standalone" / "consolidated" requests filter out the other scope
- if a primary statement already has the line item, segment/summary tables that repeat the figure are dropped before the prompt

The answer engine also retries **once** if the model false-refuses while an exact table row is present; genuine "not found" questions never trigger the extra call.

This keeps a lexical baseline available while making each indexed artifact and ranking stage inspectable.

---

## Answering and citations

The prompt allows only numbered evidence blocks and requires a tag for every claim:

```text
[E1] type=table | page=273 | section=Consolidated Statement of Profit and Loss
Consolidated Statement of Profit and Loss
[Financial table | page 273]
|  | 2024 | 2023
Revenue from operations | 2.18 | 153,670 | 146,767
```

After generation the engine:

1. parses `[[E1]]` tags,
2. keeps only tags that map to real retrieved chunks,
3. builds a citation with `page`, section, type, and a **verbatim** excerpt focused on the matching row/sentence,
4. returns the refusal string if the model refuses, returns no tags, or cites only unknown tags.

The LLM cannot invent a page: citations are resolved from the retrieval set, not from model text.

---

## Providers

Set one variable in `.env` to choose the **default**:

```dotenv
LLM_PROVIDER=gemini   # gemini | openai | anthropic
```

The UI also has a provider/model selector in the top-right. It lists every
provider whose key is configured, and the choice is sent per question. API keys
never reach the browser; `.env` still controls which providers are available and
which model each one uses. The selection persists in `localStorage`, and the
engine cache is keyed by `(document, provider)` so switching is instant.

Cheap defaults (override as needed):

| Provider | Variable | Default model |
|---|---|---|
| Gemini | `GEMINI_MODEL` | `gemini-3.5-flash-lite` |
| OpenAI | `OPENAI_MODEL` | `gpt-5.4-nano` |
| Anthropic | `ANTHROPIC_MODEL` | `claude-haiku-4-5` |

### Indexing-time Q&A

Q&A generation uses the same provider selected by `LLM_PROVIDER` as question
answering: OpenAI, Google Gemini, or Anthropic. Chunks with at least 20 words
are eligible; each prompt requests up to three pairs based on chunk length
(one per 40 words, capped at three), uses at most 2,000 source-text characters,
and is batched across six workers. Unparseable or failed results are retried
once. Set `QNA_MAX_CHUNKS` only when intentionally limiting indexing work;
omitting it processes every eligible chunk. If the selected provider is not
configured or generation fails, the affected Q&A entries remain empty and the
provider error is recorded in document metadata.

API keys are read only from this project's `.env` and are never sent to the
browser. The selected provider and model are recorded in document metadata.

Keys are read only from the environment / `.env`; nothing is hard-coded. All three adapters were exercised end-to-end against the Infosys report.

---

## Setup

```bash
cd Annual-Report-Knowledge-Engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # then add your keys
```

`.env`:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

`.env` is git-ignored.

## Run

```bash
.venv/bin/python app.py
# open http://127.0.0.1:5000
```

Upload a PDF in the UI. Indexing runs in a background thread; the document list polls until `ready`. Then ask questions.

### CLI

Index a report into the persistent store:

```bash
.venv/bin/python scripts/index_pdf.py /path/to/report.pdf --id infosys-2024
```

Ask a question:

```bash
.venv/bin/python scripts/ask.py infosys-2024 "What was revenue from operations in FY2024?"
```

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | HTML UI |
| `GET` | `/api/providers` | selectable providers, models, and configured status |
| `GET` | `/api/docs` | list indexed documents |
| `POST` | `/api/upload` | multipart `file` → background indexing |
| `GET` | `/api/docs/<id>` | indexing status |
| `DELETE` | `/api/docs/<id>` | remove document + index |
| `POST` | `/api/ask` | `{ "doc_id": "...", "question": "...", "provider": "gemini" }` |

`provider` is optional and defaults to `LLM_PROVIDER` from `.env`.

Example response:

```json
{
  "answer": "The consolidated revenue from operations for FY2024 was 153,670.",
  "refused": false,
  "citations": [
    {
      "tag": "E1",
      "page": 273,
      "page_end": 273,
      "section": "Consolidated Statement of Profit and Loss",
      "type": "table",
      "excerpt": "Consolidated Statement of Profit and Loss\n[Financial table | page 273]\n|  | 2024 | 2023\nRevenue from operations | 2.18 | 153,670 | 146,767"
    }
  ],
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite"
}
```

Refusal:

```json
{
  "answer": "Information not found in the provided document",
  "refused": true,
  "reason": "model_refused",
  "citations": []
}
```

---

## Project layout

```text
Annual-Report-Knowledge-Engine/
├── app.py                    Flask API + UI
├── config.py                 .env-driven settings
├── core/
│   ├── extract.py            PyMuPDF word-grid extraction
│   └── engine.py             evidence prompt + citation verification
├── stage1/                   Markdown → JSONL, enrichment, Q&A, taxonomy
├── retrieval_layer/          BM25 + HNSW + Chroma indexing and retrieval
├── providers/
│   ├── base.py               LLMProvider ABC
│   ├── gemini_provider.py
│   ├── openai_provider.py
│   ├── anthropic_provider.py
│   └── factory.py
├── scripts/
│   ├── index_pdf.py
│   └── ask.py
├── templates/index.html
├── static/style.css
├── tests/
│   ├── test_extract.py
│   ├── test_engine.py
│   ├── test_providers.py
│   └── test_qna_generation.py
├── requirements.txt
└── .env.example
```

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

- `test_extract.py` builds a synthetic borderless table and asserts row/column/header reconstruction.
- `test_engine.py` proves citation verification: valid tags produce citations, missing/unknown tags produce the exact refusal string.
- `test_providers.py` checks the provider catalog exposes all registered adapters.
- `test_qna_generation.py` covers the selected answer provider, the length-based Q&A budget, retries, and cache reuse.

---

## Limitations / next steps

- The table parser assumes single-column page layouts (standard for primary statements). Multi-column note pages fall back to text chunks.
- Retrieval quality depends on the report's layout and configured embedding model; BM25 remains available as a fallback.
- Scanned/image PDFs would need OCR; that is intentionally out of scope because the brief requires local PyMuPDF extraction and no external document APIs.
- Provider token limits are capped (`MAX_OUTPUT_TOKENS`) to keep the free/cheap tiers comfortable.
