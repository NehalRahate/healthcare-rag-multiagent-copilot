# Healthcare RAG Multi-Agent Copilot

A healthcare Gen AI portfolio project by **Nehal Rahate**: a FastAPI backend
with a polished static frontend, hybrid RAG over synthetic healthcare
documents, an explicit multi-agent supervisor graph, multimodal ingestion
(text / PDF / image + caption / audio transcript), citations, abstention,
safety escalation, and a golden-set evaluation harness.

**v2 — ICD-10/CPT coding dashboard:** an interactive **Django** dashboard
where a coder uploads a clinical **PDF**, FastAPI extracts and redacts the
text and **RAG-predicts ICD-10 + CPT codes** with confidence and quoted
evidence, the coder accepts/rejects/adds codes from a live catalog search,
clicks **Submit**, and the submission is saved in **both** the Django ORM
database **and** FastAPI's SQLite database, with both receipt IDs shown.

> **Synthetic data only.** Every document in this repo is invented demo data.
> The app gives general information from indexed documents; it is **not
> medical advice** and does not diagnose or treat anything. Urgent symptoms
> are escalated to emergency-care language. No real patient data, no
> employer code or data, no secrets.

The default path needs **no API key and no model download**, so anyone can
clone, run, and test it in a minute. Qdrant, an LLM generation step,
LangGraph, and OCR are clean optional adapters behind config — see
[Optional upgrades](#optional-upgrades-honest-status) for exactly what is
working by default vs. stubbed behind an interface.

## Architecture

```mermaid
flowchart TD
    UI[Frontend dashboard<br/>chat · ingest · citations · agent trace · evaluation]
    UI -->|REST| API[FastAPI backend]
    API --> INTAKE[Intake &amp; PII Redaction Agent]
    INTAKE --> ROUTER[Router / Supervisor]
    ROUTER --> RETRIEVAL[Retrieval Agent<br/>hybrid TF-IDF + BM25]
    RETRIEVAL --> CLINICAL[Clinical Information Agent<br/>grounded extractive answer]
    CLINICAL --> CODING[Coding &amp; Billing Agent<br/>ICD-10-style codes from retrieved text only]
    CODING --> SAFETY[Safety &amp; Compliance Agent<br/>red flags · abstention · disclaimer]
    SAFETY --> SUMMARY[Summarizer]
    SUMMARY --> UI
    INGEST[Multimodal ingestion<br/>text · PDF · image+caption · audio transcript] --> RETRIEVAL
    SAFETY -.->|flagged run| APPROVAL[Human approval checkpoint<br/>POST /runs/id/approve]
    RETRIEVAL -.->|optional| QDRANT[(Qdrant vector store)]
    CLINICAL -.->|optional| LLM[OpenAI-compatible LLM]
```

The graph is implemented in pure Python (`app/agents.py`, state is a plain
dict, each node is a method, every run returns a trace) and mirrored with
LangGraph's `StateGraph` in `app/graph_langgraph.py` when `langgraph` is
installed — same nodes, same edges, optional checkpointer +
`interrupt_before` for human-in-the-loop pauses.

### v2: Django coding dashboard ↔ FastAPI RAG service

```mermaid
flowchart LR
    CODER[Coder] -->|upload clinical PDF| DJ[Django dashboard<br/>:8001 · ORM · admin · audit log]
    DJ -->|POST /coding/predict| FA[FastAPI service<br/>:8000]
    FA --> EXTRACT[PDF extract per page<br/>pypdf + PII redaction]
    EXTRACT --> RAGPRED[RAG prediction<br/>hybrid retrieval over<br/>ICD-10 + CPT catalog]
    RAGPRED -->|codes · confidence · evidence p.N| DJ
    DJ -->|GET /coding/codes search| FA
    CODER -->|accept / reject / add / notes| DJ
    DJ -->|Submit: save ORM| DJDB[(Django SQLite)]
    DJ -->|POST /coding/submissions| FADB[(FastAPI SQLite)]
    DJ -->|both receipt IDs + history| CODER
```

If FastAPI is offline the dashboard shows a clear error banner instead of
crashing, and a submission that only reaches Django is honestly marked
`partial` (HTTP 207) rather than pretending both saves happened.

## Features

- **Frontend dashboard** (no build step): ask questions, sample-question
  chips, document ingest with modality selection, citations panel with
  per-hit scores, agent-trace timeline with timings, evaluation panel,
  indexed-documents list, safety disclaimer banner.
- **Hybrid retrieval**: chunking with overlap (110 words / 25 overlap),
  TF-IDF cosine blended with BM25 keyword scoring. Every citation carries
  hybrid, TF-IDF, and BM25 scores plus query-term coverage.
- **Abstention instead of hallucination**: answers require a hybrid-score
  threshold *and* real query-term coverage, so one shared word cannot make
  an unrelated chunk look relevant.
- **Multi-agent orchestration**: Intake & PII Redaction → Supervisor Router
  → Retrieval → Clinical Information → Coding & Billing → Safety &
  Compliance → Summarizer, with a per-run trace and an in-memory run store.
- **Coding suggestions with guardrails**: ICD-10-style codes are suggested
  only on coding/billing intent and only when they literally appear in
  retrieved text, with source and confidence.
- **Healthcare safety**: PII redaction (email, phone, card, SSN-like,
  labelled MRN/member IDs) before indexing and answering; urgent red-flag
  detection (chest pain, breathing difficulty, stroke signs, suicidal
  intent, …) that escalates and flags the run for human approval instead
  of answering from documents.
- **Multimodal ingestion**: paste text, paste an audio transcript, upload
  txt/md, upload PDF (text extracted with `pypdf`), upload png/jpg with an
  optional caption/extracted text. Images without OCR/caption are stored
  as metadata with an honest `awaiting_ocr` status — **no OCR result is
  ever fabricated**.
- **ICD-10/CPT coding workflow (v2)**: drag-and-drop PDF upload with
  progress steps (Upload → Extract → RAG Predict → Review → Submit),
  predicted code cards with confidence bars and page-numbered evidence
  quotes, accept/reject toggles, live catalog search with manual add,
  selected-code chips, coder notes, stat cards, confidence chart, toast
  notifications, submission history, and a one-click sample-note demo.
  Only codes in the demo catalog (`data/code_catalog.json`, 20 ICD-10 +
  15 CPT) can ever be predicted or submitted — nothing is invented, weak
  evidence is flagged low-confidence, and unrelated documents abstain.
- **Evaluation harness**: 17-question golden set (14 answerable, 3
  abstention cases) measuring recall@k, grounded rate, and abstention
  accuracy separately, via API, script, dashboard, and CI.

## Stack

Python 3.10+ · FastAPI · Django 5 · Pydantic · SQLite · vanilla HTML/CSS/JS · pytest · Docker ·
GitHub Actions. Optional: Qdrant, LangGraph, OpenAI-compatible LLM,
Tesseract OCR.

## Quickstart

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Using `.venv\Scripts\python.exe` directly avoids PowerShell execution-policy
blocks on `Activate.ps1`. Then open <http://localhost:8000/> for the
dashboard and <http://localhost:8000/docs> for Swagger UI.

#### v2 coding dashboard (two terminals)

Terminal 1 — FastAPI RAG/coding service (from the project root):

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Terminal 2 — Django dashboard:

```powershell
cd django_dashboard
..\.venv\Scripts\python.exe manage.py migrate
..\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8001
```

Open <http://127.0.0.1:8001>, click **Try sample clinical note** for an
instant demo, or generate a sample PDF and upload it:

```powershell
.venv\Scripts\python.exe scripts\make_sample_pdf.py
```

Review the predicted ICD/CPT codes, accept/reject/add, then click
**SUBMIT** — you should see a Django submission ID (`DJ-…`) and a FastAPI
receipt ID (`FA-…`).

### macOS / Linux (bash)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/uvicorn app.main:app --reload
```

### Docker

```bash
docker compose up --build
```

Starts the FastAPI service on 8000, the Django coding dashboard on 8001
(<http://localhost:8001>), plus a Qdrant container on 6333 (Qdrant is
optional and off by default; the compose file just makes it available).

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
`POST /runs/{run_id}/approve`, plus the dashboard at `GET /`.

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
