# Document Delta & Grounded Chat

Compare two document revisions, produce a structured **delta report**, and answer questions with **cited, grounded chat** over both PIDs and that report.

Formats in scope: **native PDF**, **scanned PDF** (OCR), and **DWG** (real adapter seam + stub/ezdxf backends). Stack: Python 3.11+, FastAPI, RapidFuzz alignment, FAISS retrieval, swappable LLM.

---

## Table of contents

1. [How to run](#how-to-run)
2. [Demo instructions](#demo-instructions)
3. [Architecture](#architecture)
4. [Design decisions](#design-decisions)
5. [Tradeoffs](#tradeoffs)
6. [Observability](#observability)
7. [Evaluation](#evaluation)
8. [Known limitations](#known-limitations)
9. [Future improvements](#future-improvements)
10. [Repo map](#repo-map)
11. [What we deliberately cut](#what-we-deliberately-cut)

---

## How to run

### Prerequisites

- Python **3.11+**
- Optional: Tesseract / OCRmyPDF for scanned PDFs; `ezdxf` for DXF/DWG experiments; OpenAI key for live chat

### Setup

```bash
cd delta-chat
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,llm]"        # add ,[ocr],[cad],[retrieval] as needed
cp .env.example .env               # set OPENAI_API_KEY for live chat
```

| Extra | When to install |
|-------|-----------------|
| `[dev]` | pytest, FAISS (hashing embeddings work offline) |
| `[llm]` | OpenAI SDK for live grounded chat |
| `[ocr]` | pytesseract / ocrmypdf / layoutparser |
| `[cad]` | ezdxf |
| `[retrieval]` | sentence-transformers (better embeddings than hashing) |

### Start the API

```bash
make run
# or: uvicorn delta_chat.main:app --reload --port 8000
```

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health: `GET /health`

### Makefile targets

| Command | Purpose |
|---------|---------|
| `make run` / `make chat` | API on `:8000` (includes `/chat`) |
| `make eval` | Evaluation harness + printed scorecard |
| `make test` | Unit + integration tests |

### Environment (see `.env.example`)

| Variable | Role |
|----------|------|
| `LLM_PROVIDER` | `openai` (default); Claude/Gemini seams exist |
| `LLM_MODEL` | e.g. `gpt-4o-mini` |
| `OPENAI_API_KEY` | Required for live chat only |
| `API_KEY` | Optional; when set, require `X-API-Key` on non-public routes |
| `CORS_ORIGINS` | Comma-separated allowlist |
| `MAX_UPLOAD_BYTES` | Upload size cap (default 50 MiB) |
| `EMBEDDING_BACKEND` | `hashing` (default, offline) or `sentence-transformers` |
| `EMBEDDING_DIMENSIONS` | Vector size (default `64` for hashing) |

**Never commit real keys.** `.env` is gitignored.

### Tests

```bash
make test
# or: pytest
```

---

## Demo instructions

Short form: [DEMO.md](DEMO.md). Provenance notes: [data/samples/PROVENANCE.md](data/samples/PROVENANCE.md).

**Goal:** one compare + one grounded chat exchange in a few minutes. Prefer Swagger at `/docs` if you do not want curl.

### 1. Start the server

```bash
source .venv/bin/activate
pip install -e ".[dev,llm]"
# export OPENAI_API_KEY=sk-...   # needed for non-scripted chat
make run
```

### 2. Upload two revisions

Use any two related PDFs (e.g. two P&ID exports). From the repo root:

```bash
BASE=$(curl -s -F file=@/path/to/rev-a.pdf -F revision_label=A \
  http://localhost:8000/upload)
REV=$(curl -s -F file=@/path/to/rev-b.pdf -F revision_label=B \
  http://localhost:8000/upload)
echo "$BASE"
echo "$REV"
# note base_pid / revised_pid from JSON
```

### 3. Compare → report

```bash
curl -s -X POST http://localhost:8000/compare \
  -H 'content-type: application/json' \
  -d "{\"base_pid\":\"<pid-a>\",\"revised_pid\":\"<pid-b>\"}" | jq .
```

Save `comparison_id` / `report_id` from the response.

```bash
# Raw Markdown (open in browser or save to .md)
curl -s "http://localhost:8000/report/<report_id>?format=markdown"
# Machine JSON payload only
curl -s "http://localhost:8000/report/<report_id>?format=json" | jq .
# API envelope (markdown + json_payload fields)
curl -s "http://localhost:8000/report/<report_id>" | jq -r .markdown
```

### 4. Grounded chat

```bash
curl -s -X POST http://localhost:8000/chat \
  -H 'content-type: application/json' \
  -d '{
    "comparison_id": "<comparison_id>",
    "question": "What changed between the two revisions?"
  }' | jq .
```

Expect an answer with `[n]` citation markers, or exactly:

`I could not find supporting evidence.`

### 5. Inspect a trace

After any request, open:

```text
traces/<correlation-id-or-request-id>.json
traces/app.jsonl
```

Response headers include `X-Request-ID` and `X-Response-Time-ms`.

### 6. Offline eval scorecard (no API key)

```bash
make eval
```

Shows delta P/R/F1, chat correctness / groundedness / citation accuracy, and a candid failure table. JSON copy: `eval/results/scorecard-latest.json`.

---

## Architecture

Hexagonal layout: **domain** stays pure; **services** orchestrate; **adapters** talk to PDFs, OCR, LLMs, disk, and OpenTelemetry; **API** is a thin transport.

```text
INPUTS · two PIDs
        │
        ▼
┌───────────────────┐
│ Format adapters   │  Native PDF · Scanned PDF (+ OCR) · DWG
│ AdapterRegistry   │
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ CanonicalDocument │  pages · text blocks · geometry · bboxes · confidence
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ AlignmentEngine   │  RapidFuzz text + spatial IoU → match / move / modify
│ DeltaEngine       │  classify → confidence → Delta[]
│ ReportGenerator   │  Markdown + JSON (also indexed for chat)
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ RetrievalIndex    │  PID A · PID B · delta report → FAISS
│ GroundedChat      │  retrieve → LLM (swappable) → cite-or-refuse
└───────────────────┘
          │
          ▼
   Observability (OTel + JSON logs + traces/)
   Evaluation (labeled cases → scorecard)
```

### Package layout

```text
src/delta_chat/
  domain/           # CanonicalDocument, Delta, Citation, …
  ports/            # FormatAdapter, LLMProvider, Tracer, …
  adapters/         # PDF / OCR / DWG / OpenAI / FAISS / OTel
  services/         # ingest pipeline, delta, report, chat, compare
  api/              # FastAPI routes + schemas
  config/           # Settings + DI container
  observability/    # correlation id, middleware, JSON logging, trace store
  eval/             # metrics, runner, scorecard (used by make eval)

eval/datasets/      # labeled ground truth
traces/             # per-request JSON + app.jsonl
docs/               # deeper architecture notes
```

### Request pipeline (`POST /compare`)

Traced stages: **ingest** → **align** → **compute** → **report** → **index**.

Chat (`POST /chat`) retrieves over the comparison index, calls the LLM only when evidence exists, and refuses without valid `[n]` citations.

### API surface

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/upload` | Store a file → `pid` |
| `POST` | `/compare` | Delta + report + retrieval index |
| `GET` | `/report/{report_id}` | Markdown + JSON report |
| `POST` | `/chat` | Grounded Q&A with citations |
| `GET` | `/docs` | OpenAPI / Swagger |
| `GET` | `/health` | Liveness |

---

## Design decisions

| Decision | Choice | Why |
|----------|--------|-----|
| **Architecture** | Hexagonal (`domain` / `ports` / `adapters` / `services`) | New formats and LLMs plug in without editing the delta engine |
| **Canonical seam** | Element-centric pages (text, notes, dimensions, geometry + bbox) | Format-agnostic downstream; DWG entities map into the same model |
| **Delta path** | Deterministic (RapidFuzz + spatial rules); **no LLM in delta** | Reproducible reports; meaningful P/R/F1; clear answer to “where is the LLM?” |
| **LLM placement** | Chat only (behind `LLMProvider`) | Isolate non-determinism; business code never imports the OpenAI SDK |
| **Alignment** | Text similarity + bbox IoU / proximity, greedy bipartite match | Strong signal on P&ID-style tags and notes without needing embeddings for v1 |
| **Retrieval** | FAISS + hashing or sentence-transformers | Offline-friendly defaults; upgrade path via settings |
| **Grounding** | Cite-or-refuse (`I could not find supporting evidence.`) | Prefer refusal over hallucination |
| **DWG** | Real `DWGAdapter` + `DwgBackend` port (`Stub` / `Ezdxf`) | Seam is real, not a comment; full CAD parse deferred |
| **Observability** | OTel SDK + file traces under `traces/` | Inspectable without a SaaS collector for the take-home |
| **Eval** | Labeled JSON + offline scripted LLM | `make eval` is regression-comparable without API spend |

Deeper notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md), [docs/DATA_FLOW.md](docs/DATA_FLOW.md), [docs/CLASS_DIAGRAM.md](docs/CLASS_DIAGRAM.md).

---

## Tradeoffs

| Area | We chose | Alternative we rejected (for now) | Cost of our choice |
|------|----------|-----------------------------------|--------------------|
| Delta intelligence | Heuristic align + rules | LLM-as-diff or vision model | Misses near-identical tag suffixes (e.g. `PT-101`→`PT-101A` above identical threshold) |
| Embeddings default | Hashing | Always sentence-transformers | Weaker semantic retrieval offline; fine for demos/eval |
| Vector store | In-process FAISS | Chroma / pgvector | Not multi-process durable |
| Scanned PDF | OCR pipeline with fallbacks | Vision-LLM page understanding | OCR quality bounds recall on dirty scans |
| DWG | Stub / ezdxf seam | Full AutoCAD convert + geometry diff | Geometry-heavy CAD changes under-detected |
| Chat citations | Marker protocol `[n]` + validation | Tool-calling / structured outputs only | Depends on model obeying prompt; we refuse if it doesn’t |
| UI | API + Swagger | Polished SPA | Reviewers use `/docs` or curl |
| Markup overlay | Deferred (bonus) | Annotated PDF export | No redline visual yet |

**Depth over breadth:** two solid PDF paths + a real DWG seam, instrumented and evaluated, beats a shallow “all three formats + UI” demo.

---

## Observability

Every HTTP request gets a **correlation / request id** (`X-Request-ID`, generated if missing) and **timing** (`X-Response-Time-ms`).

| Signal | Where |
|--------|--------|
| Structured JSON logs | stdout + `traces/app.jsonl` |
| Per-request traces | `traces/{correlation_id}.json` + `traces/index.jsonl` |
| Pipeline spans | `ingest`, `align`, `compute`, `report`, `retrieval.index`, `llm.complete`, … |
| LLM telemetry | model, prompt/completion/total tokens, estimated cost USD, latency ms |
| OpenTelemetry | SDK spans mirrored into the file trace store (no external collector required) |

Example log line shape:

```json
{
  "ts": "…",
  "level": "INFO",
  "logger": "delta_chat.services.pipeline.compare",
  "message": "compare.done",
  "correlation_id": "…",
  "path": "/compare"
}
```

Failures (bad OCR, DWG parse issues, LLM errors) are logged and recorded on spans rather than swallowed.

---

## Evaluation

### Run

```bash
make eval
```

Offline by default: real **AlignmentEngine + DeltaEngine**, hashing embeddings, **scripted LLM** responses from the dataset (no API key). Results are comparable across runs for regression checks.

### Metrics

| Metric | Meaning |
|--------|---------|
| **Precision / Recall / F1** | Predicted deltas vs labeled changes (kind required; type/page/text soft match) |
| **Chat correctness** | Required tokens present, or correct refusal |
| **Groundedness** | Answer is grounded with citations (or a correct refuse) |
| **Citation accuracy** | `[n]` markers resolve to retrieved evidence |

### Dataset

| Case | Exercises |
|------|-----------|
| `pump_sheet_rev` | Dimension modify, note delete, valve add; **known-hard** near-identical tag suffix |
| `transmitter_retag` | Clear retag + moved note; grounded chat |

Files: [`eval/datasets/`](eval/datasets/). Scorecards: `eval/results/scorecard-latest.json` and `.txt`.

### Honesty

The scorecard prints a **candid failure table**. Example known limitation: `PT-101`→`PT-101A` can exceed `identical_text_threshold` (0.97) and be dropped as identical — labeled `known_hard` so regressions elsewhere still show up cleanly.

---

## Known limitations

1. **DWG** — production-quality entity/layer/dimension extraction is incomplete; stub/ezdxf path proves the seam.
2. **Scanned PDFs** — quality tracks OCR/layout availability; CI often mocks or skips heavy OCR deps.
3. **Geometry / pixel CAD diff** — text/notes/dimensions first; vector geometry alignment is shallow.
4. **Hashing embeddings** — not semantic; use `EMBEDDING_BACKEND=sentence-transformers` for better chat retrieval.
5. **In-memory comparison store** — indexes do not survive process restart (TTL + capacity cap apply in-process).
6. **LLM non-determinism** — live chat can vary; eval uses scripted replies for stable scorecards (add live-judge separately).
7. **No markup overlay yet** — bonus redline PDF/image export not shipped.
8. **No multi-tenant auth model** — optional shared `API_KEY` only; not per-tenant IAM.
9. **Large multi-sheet sets** — not tuned for hundreds of sheets (chunking/indexing would need batching and better page routing).
10. **Claim-support heuristic** — token/fuzzy overlap can still miss paraphrase-heavy grounded answers or allow weak overlaps; tighten with NLI later.

---

## Future improvements

With more time, in rough priority order:

1. **Markup bonus** — draw delta bboxes onto PDF pages (annotated export).
2. **Stronger retrieval** — default to sentence-transformers; page-aware hybrid BM25 + vectors; delta-first routing for “what changed?” queries.
3. **Real DWG path** — ODA/ezdxf convert, layer/block/dimension entities in canonical form, geometry IoU matching.
4. **Vision assist for scans** — layout + VLM fallback when OCR confidence is low.
5. **Durable stores** — Postgres/S3 for uploads; pgvector/Chroma for indexes.
6. **Live LLM-as-judge** option in eval (validated against the scripted set) + adversarial hallucination suite.
7. **NLI / entailment** for citation support instead of token overlap.
8. **Cost/latency budgets** — dashboards from `traces/` (p50/p95, $/question).
9. **Minimal UI** — upload / side-by-side report / chat panel on top of the existing API.
10. **Docker Compose** one-shot demo with sample pair baked in.

---

## Repo map

```text
delta-chat/
├── README.md                 ← you are here
├── Makefile                  ← make run | make eval | make test
├── pyproject.toml
├── .env.example
├── docs/                     ← architecture & design deep-dives
├── src/delta_chat/           ← application code
├── eval/
│   ├── datasets/             ← ground truth
│   ├── run_eval.py
│   └── results/              ← scorecards (gitignored)
├── data/                     ← uploads / samples
├── traces/                   ← request traces (gitignored contents)
└── tests/
```

---

## What we deliberately cut

| Cut | Reason |
|-----|--------|
| Full DWG / CAD geometry diff | Time; adapter + backend port is the acceptance seam |
| Polished web UI | API + Swagger covers the demo path |
| Markup overlay | Bonus after core A–D, observability, and eval |
| Auth, multi-tenancy, SaaS tracing | Out of assignment scope |
| LLM inside the delta engine | Would break determinism and muddy eval |

---

## License / submission notes

Built as an Applied AI take-home: judgment, instrumentation, and evaluation rigor over pixel-perfect UI. AI-assisted coding was used; every line is owned and defendable in follow-up.
