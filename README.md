# Healthcare RAG Multi-Agent Copilot

**Upload a clinical PDF → RAG predicts ICD-10 + CPT codes with evidence → coder reviews → Submit saves to the database.**

A healthcare Gen AI portfolio project by **Nehal Rahate**: an interactive
**Django** coding dashboard backed by a **FastAPI** RAG service, plus a
multi-agent healthcare document copilot with citations, abstention, safety
escalation, and a measured evaluation harness. Runs locally with **no API
key and no model download**.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-RAG%20service-009688?logo=fastapi&logoColor=white)
![Django 5](https://img.shields.io/badge/Django-5-dashboard-092E20?logo=django&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-hybrid%20TF--IDF%20%2B%20BM25-2563EB)
![Tests](https://img.shields.io/badge/tests-30%20pytest%20%2B%208%20Django-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

![ICD-10 / CPT Coding Dashboard preview — PDF upload, predicted codes with confidence and evidence, Submit button, submission history](docs/assets/dashboard-preview.svg)

## What this does in 30 seconds

1. **Upload** — a coder drags a clinical PDF onto the Django dashboard
   (or clicks *Try sample clinical note* for an instant demo).
2. **Extract + redact** — FastAPI extracts the PDF text page by page and
   redacts PII before anything is stored or indexed.
3. **RAG predict** — hybrid TF-IDF + BM25 retrieval over an ICD-10 + CPT
   catalog predicts codes, each with a **confidence score and a quoted
   evidence sentence with its PDF page number**. Only catalog codes can
   ever be predicted; weak evidence is flagged, unrelated documents abstain.
4. **Review** — the coder accepts/rejects predictions, searches the live
   catalog (loaded from FastAPI) to add codes manually, and adds notes.
5. **Submit** — one click saves the submission in **both** the Django ORM
   database **and** FastAPI's database; both receipt IDs (`DJ-…`, `FA-…`),
   the history table, and the stats update immediately.

![Animated demo walkthrough — upload PDF, predictions appear, coder review, submit success](docs/assets/demo-walkthrough.svg)

![Five-step workflow — upload PDF, extract and redact, RAG predict ICD/CPT, coder review, submit to DB](docs/assets/workflow.svg)

> **Synthetic data only.** Every document in this repo is invented demo
> data — no real patient data, no employer code or data, no secrets. This
> is a coding-assist demo, **not medical advice** and not a certified
> coding tool: a qualified human coder must verify every code against the
> official ICD-10-CM/CPT code sets.

## See it work: sample result

The built-in synthetic note (diabetes + hypertension follow-up, ECG, labs)
predicts:

| Code | Type | Description | Confidence | Evidence from the PDF |
|---|---|---|---:|---|
| 99213 | CPT | Office/outpatient visit, established patient, low complexity | 0.85 | “Office visit, established patient…” · p.1 |
| E11.9 | ICD-10 | Type 2 diabetes mellitus without complications | 0.84 | “type 2 diabetes mellitus managed with metformin” · p.1 |
| I10 | ICD-10 | Essential (primary) hypertension | 0.81 | “essential hypertension managed with amlodipine” · p.1 |
| 93000 | CPT | ECG, routine with interpretation and report | 0.79 | “A 12-lead ECG was performed…” · p.1 |
| 85025 | CPT | Complete blood count (CBC) with automated differential | 0.76 | “Complete blood count (CBC) ordered…” · p.1 |

![Prediction card close-up — E11.9 with confidence bar, retrieval scores, quoted evidence and page number](docs/assets/prediction-evidence.svg)

## Architecture

![System architecture — Browser to Django dashboard (8001) to FastAPI RAG service (8000), catalog retrieval, Django and FastAPI databases, optional Qdrant/LLM](docs/assets/architecture.svg)

- **Django dashboard (port 8001)** — the interactive UI: stat cards,
  5-step progress, drag-and-drop PDF upload, prediction cards with
  confidence bars and evidence, live catalog search, selected-code chips,
  coder notes, Submit, submission history, Django admin + audit log.
- **FastAPI service (port 8000)** — PDF extraction, PII redaction, RAG
  code prediction, catalog search, submission store, stats — plus the
  multi-agent document copilot (`/ask`, `/ingest`, `/evaluate`).
- **Databases** — Django ORM (SQLite) owns cases/submissions/audit;
  FastAPI keeps its own SQLite submission store. Submit writes to both;
  if FastAPI is offline the dashboard shows a clear error and a
  Django-only save is honestly marked `partial` (HTTP 207).
- **Optional upgrades** — Qdrant vectors, OpenAI-compatible LLM
  generation, LangGraph mirror, OCR: implemented behind config, off by
  default (see [Optional upgrades](#optional-upgrades-honest-status)).

The multi-agent copilot graph is implemented in pure Python
(`app/agents.py`: Intake & PII Redaction → Supervisor Router → Retrieval →
Clinical Information → Coding & Billing → Safety & Compliance →
Summarizer, every run returns a trace) and mirrored with LangGraph's
`StateGraph` in `app/graph_langgraph.py` when `langgraph` is installed.

## Features

| Area | What's included |
|---|---|
| 🖥️ Django dashboard | Drag-and-drop PDF upload, progress steps, stat cards, confidence chart, toasts, history table, sample-note demo, no external CDN |
| 🤖 RAG code prediction | Hybrid TF-IDF + BM25 over 20 ICD-10 + 15 CPT catalog entries; confidence, retrieval scores, page-numbered evidence quotes; low-confidence flags; abstention on unrelated documents |
| 🔎 Live catalog search | Code lookup loaded from FastAPI (`GET /coding/codes`); manual add/remove with selected-code chips |
| 🚀 Dual-DB submit | Django ORM + FastAPI SQLite in one click, both receipt IDs shown, honest `partial` status on failure |
| 🧠 Multi-agent copilot | Supervisor graph with per-run trace, human-approval checkpoint, grounded extractive answers with citations |
| 📄 Multimodal ingestion | Text, audio transcript, txt/md, PDF (`pypdf`), image + caption; honest `awaiting_ocr` instead of fabricated OCR |
| 🛡️ Healthcare safety | PII redaction before indexing/storage, red-flag escalation, no-diagnosis guardrails, disclaimers in UI and API |
| 📊 Evaluation | 17-question golden set: recall@4, grounded rate, abstention accuracy — via API, script, dashboard, and CI |
| 🐳 DevOps | Docker Compose (FastAPI + Django + Qdrant), GitHub Actions CI, 30 pytest + 8 Django tests |

**Stack:** Python 3.10+ · Django 5 · FastAPI · Pydantic · SQLite ·
vanilla HTML/CSS/JS · pytest · Docker · GitHub Actions.
Optional: Qdrant, LangGraph, OpenAI-compatible LLM, Tesseract OCR.

## Quickstart

### Windows (PowerShell) — two terminals

First time only, from the project root:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Terminal 1 — FastAPI RAG/coding service:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Terminal 2 — Django dashboard:

```powershell
cd django_dashboard
..\.venv\Scripts\python.exe manage.py migrate
..\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8001
```

Open <http://127.0.0.1:8001>, click **Try sample clinical note**, review
the predicted ICD/CPT codes, then click **SUBMIT** — you should see a
Django ID (`DJ-…`) and a FastAPI receipt (`FA-…`). To test a real PDF
upload, generate one first with
`.venv\Scripts\python.exe scripts\make_sample_pdf.py`, or upload your own
synthetic clinical PDF.

Using `.venv\Scripts\python.exe` directly avoids PowerShell
execution-policy blocks on `Activate.ps1`. The FastAPI-only copilot
dashboard and Swagger UI are at <http://localhost:8000/> and
<http://localhost:8000/docs>.

### macOS / Linux (bash)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000          # terminal 1
cd django_dashboard && ../.venv/bin/python manage.py migrate \
  && ../.venv/bin/python manage.py runserver 127.0.0.1:8001   # terminal 2
```

### Docker

```bash
docker compose up --build
```

Starts FastAPI on 8000, the Django dashboard on 8001
(<http://localhost:8001>), plus a Qdrant container on 6333 (optional and
off by default; compose just makes it available).

### Run the tests

```powershell
.venv\Scripts\python.exe -m pytest -q
cd django_dashboard
..\.venv\Scripts\python.exe manage.py test
```

## API examples

```bash
curl localhost:8000/health

curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long does a standard prior authorization decision take?"}'

curl -X POST localhost:8000/ingest/text -H 'Content-Type: application/json' \
  -d '{"source": "clinic_policy.txt", "text": "The clinic opens at 8 in the morning.", "modality": "text"}'

curl -X POST localhost:8000/ingest/file -F file=@policy.pdf
curl -X POST localhost:8000/ingest/file -F file=@scan.png -F caption="Photo of a discharge summary"

curl localhost:8000/documents
curl -X POST localhost:8000/evaluate -H 'Content-Type: application/json' -d '{"top_k": 4}'
curl -X POST localhost:8000/runs/<run_id>/approve
```

Coding endpoints (v2):

```bash
curl -X POST localhost:8000/coding/predict -F file=@sample_clinical_note.pdf
curl -X POST localhost:8000/coding/predict-text -H 'Content-Type: application/json' \
  -d '{"text": "Established patient office visit. Type 2 diabetes on metformin. ECG performed."}'
curl 'localhost:8000/coding/codes?query=diabetes&type=ICD-10'
curl localhost:8000/coding/codes/E11.9
curl -X POST localhost:8000/coding/submissions -H 'Content-Type: application/json' \
  -d '{"case_ref":"DJ-CASE-1","codes":[{"code":"E11.9","type":"ICD-10","confidence":0.84}]}'
curl localhost:8000/coding/submissions
curl localhost:8000/coding/stats
```

Endpoints: `GET /health`, `POST /ingest/text`, `POST /ingest/file`,
`POST /ask`, `GET /documents`, `POST /evaluate`, `GET /runs/{run_id}`,
`POST /runs/{run_id}/approve`, the coding endpoints above
(`/coding/predict`, `/coding/predict-text`, `/coding/codes`,
`/coding/submissions`, `/coding/stats`), plus the copilot dashboard at
`GET /` and the Django coding dashboard on port 8001.

## Evaluation results (measured)

Golden set: 17 questions over the 4 synthetic sample documents
(14 answerable, 3 unanswerable), `top_k=4`, default configuration:

| Metric | Result |
|---|---|
| Recall@4 | **1.00** |
| Grounded rate (answerable questions) | **1.00** |
| Abstention accuracy (unanswerable questions) | **1.00** |
| Test suite | **30 passed** (`python -m pytest -q`) + **8 Django tests** (`cd django_dashboard && python manage.py test`) |

Reproduce with `python scripts/evaluate.py` or the dashboard's evaluation
panel. Small synthetic corpus, so treat the perfect scores as "the harness
works and the pipeline is coherent", not as a production claim — the
interesting part is that retrieval, grounding, and abstention are measured
separately and would catch regressions independently.

## Design decisions and trade-offs

- **No-key default retrieval.** TF-IDF + BM25 hybrid runs anywhere and its
  failure modes are visible and explainable in an interview. Dense
  embeddings + Qdrant are the documented upgrade path behind the same
  retriever interface; the trade-off is weaker paraphrase handling today.
- **Extractive answers by default.** Sentences are quoted verbatim from
  cited chunks, so grounding is auditable. The optional LLM step rewrites
  over the same retrieved context with the same citations/abstention rules
  and falls back to extractive on any error.
- **Abstention gate = score + coverage.** A hybrid-score threshold alone
  let a single shared word ("which") clear the bar on an unrelated
  question; requiring matched query terms fixed it. Found by the golden
  set, which is what the golden set is for.
- **Pure-Python graph + LangGraph mirror.** The orchestration logic is
  framework-independent and fully tested; LangGraph compiles the identical
  nodes/edges when installed, including checkpoint/human-in-the-loop hooks.
- **Safety before helpfulness.** Red-flag questions never get a document
  answer, however relevant a chunk looks; they get escalation language and
  a human-approval flag.
- **Honest multimodal.** PDFs without extractable text and images without
  OCR/caption report their real status instead of being indexed as noise.

## Optional upgrades (honest status)

| Capability | Status |
|---|---|
| Hybrid TF-IDF + BM25 retrieval, citations, abstention | ✅ Working by default |
| Multi-agent graph, trace, run store, approval checkpoint | ✅ Working by default |
| Frontend dashboard, multimodal ingest (txt/md/pdf/image+caption/transcript) | ✅ Working by default |
| PDF text extraction | ✅ Working with `pypdf` (in requirements) |
| LangGraph `StateGraph` mirror | 🔌 Implemented, guarded import — `pip install langgraph` to use |
| Qdrant vector store adapter | 🔌 Interface + client code implemented; needs `qdrant-client`, a running Qdrant, and your embedding model — not wired into the default path |
| LLM generation (OpenAI-compatible) | 🔌 Implemented behind `ENABLE_LLM_GENERATION` + API key; extractive fallback; untested against a live endpoint in CI |
| OCR for images | 🔌 Adapter interface + Tesseract implementation behind optional deps; default is an honest no-OCR placeholder |

## Safety and privacy

- Synthetic sample data only: discharge instructions, diabetes education,
  prior-authorization policy, appointment/billing policy.
- PII is redacted before indexing and before answering (demo-grade pattern
  redaction, not certified de-identification).
- No diagnosis, no treatment advice, disclaimer in the UI and every API
  response, emergency escalation for red-flag symptoms.
- Suggested codes are synthetic examples extracted from retrieved text,
  never a coding decision.
- No secrets in the repo; configuration is via environment (`.env.example`).

## Project layout

```
app/
  main.py            FastAPI app + endpoints + static dashboard
  coding.py          ICD/CPT RAG predictor (catalog retrieval + evidence)
  coding_api.py      /coding/* router (predict, search, submit, stats)
  coding_db.py       FastAPI-side SQLite submission store
django_dashboard/    Django project: coding dashboard (models, views,
                     templates, static JS/CSS, admin, tests, migrations)
  agents.py          Supervisor graph, nodes, run store, approval checkpoint
  graph_langgraph.py LangGraph mirror of the same graph (guarded import)
  rag.py             Chunking + hybrid TF-IDF/BM25 retriever
  multimodal.py      Text / PDF / image / transcript extraction
  adapters.py        Optional Qdrant, LLM, OCR adapters
  evaluation.py      Golden-set metrics
  pii.py             PII redaction
  seed.py            Loads synthetic sample documents
  static/            Dashboard (index.html, styles.css, app.js)
data/
  sample_documents/  4 synthetic healthcare documents
  golden_qa.json     17-question evaluation set
  code_catalog.json  Demo ICD-10 (20) + CPT (15) catalog with guidelines
  sample_clinical_note.txt  Synthetic note for the coding demo
docs/assets/         README visuals (SVG: dashboard, workflow,
                     architecture, animated demo, evidence close-up)
scripts/evaluate.py  CLI evaluation runner
scripts/make_sample_pdf.py  Generate a sample clinical PDF to upload
tests/               30 pytest tests (core, agents, evaluation, API, coding)
```

## Honest limitations (v2 coding workflow)

- The code catalog is a **demo subset** (35 common codes), not the official
  ICD-10-CM/CPT code sets; a human coder must verify every code.
- Prediction is lexical RAG (TF-IDF + BM25): strong on documented terms,
  weaker on paraphrase than dense embeddings; confidence is a heuristic
  blend, not a calibrated probability.
- Scanned-image PDFs need OCR before prediction; the API says so instead
  of guessing. PII redaction is demo-grade pattern matching.
- Django dev server + SQLite + no auth: a portfolio demo, not a production
  coding platform. Set `DJANGO_SECRET_KEY`/`DJANGO_DEBUG=false` beyond local use.

## Roadmap

- Dense embeddings + Qdrant as the primary retriever; compare recall@k and
  latency against the hybrid baseline on a larger golden set.
- Reranking (cross-encoder) and query rewriting; measure whether they help.
- Real OCR/vision adapter for scanned documents; speech-to-text for audio.
- Persistent run store + reviewer queue UI for flagged runs.
- Auth, rate limiting, and audit logging before any non-demo deployment.

## Interview talking points

- Why hybrid search: BM25 catches exact clinical terms and codes, TF-IDF
  catches wording overlap; dense vectors are the next step, measured
  against this baseline.
- How abstention works and the bug the golden set caught (single-word
  BM25 inflation) — evaluation as a design tool, not a report card.
- Why agents are separate nodes with a trace: routing, coding, and safety
  have different failure modes and different owners in a real system.
- Human-in-the-loop: flagged runs pause for approval; LangGraph
  checkpointer/interrupt mirrors the same checkpoint.
- Healthcare constraints shaping design: PII redaction, no-diagnosis
  guardrails, synthetic data, auditability of every answer.

## License

MIT — see [LICENSE](LICENSE).
