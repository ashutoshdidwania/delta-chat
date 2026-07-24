# Architecture — Document Delta & Grounded Chat

> **Phase 0 deliverable.** Interfaces + models only. No business-logic implementation yet.
> Awaiting approval before Phase 1 (ingestion adapters).

---

## 1. Problem framing

Given two **PIDs** (document revision identifiers), the system:

1. Resolves bytes + metadata for each revision
2. Normalizes each into a **canonical representation** via format adapters
3. Computes a structured **delta** (align → classify → confidence)
4. Emits a **delta report** (Markdown + JSON)
5. Serves a **grounded RAG chat** over PID A, PID B, and the report
6. Records **traces / metrics / structured logs**
7. Scores itself via an **evaluation harness**

---

## 2. Architectural style

**Hexagonal (ports & adapters) + layered services.**

| Layer | Responsibility | Depends on |
|-------|----------------|------------|
| `api/` | HTTP (FastAPI) — transport only | services via DI |
| `services/` | Use-cases / orchestration | ports + domain |
| `domain/` | Canonical models, enums, value objects | nothing |
| `ports/` | Abstract interfaces (ABC / Protocol) | domain |
| `adapters/` | Concrete I/O (PDF, OCR, LLM, storage, OTel) | ports + domain |
| `observability/` | Cross-cutting tracer/logger facades | ports |
| `eval/` | Offline scoring harness | services + domain |

**SOLID mapping**

| Principle | How we apply it |
|-----------|-----------------|
| **S** | One adapter per format; aligner ≠ classifier ≠ reporter; chat retriever ≠ answer synthesizer |
| **O** | New formats = new `FormatAdapter` impl; new LLMs = new `LLMProvider` — no core edits |
| **L** | All adapters honor the same contract; DWG stub returns typed empty/partial canonical docs, never raises “not implemented” into the engine |
| **I** | Narrow ports (`OCREngine`, `EmbeddingProvider`, `VectorStore`) instead of a god “AIClient” |
| **D** | Services depend on ports; FastAPI `Depends` wires adapters at composition root |

---

## 3. Folder structure (target)

```
delta-chat/
├── README.md
├── .env.example
├── Makefile
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md          ← this file
│   ├── CLASS_DIAGRAM.md
│   └── DATA_FLOW.md
├── src/delta_chat/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app factory (later)
│   ├── config/
│   │   ├── settings.py          # pydantic-settings from env
│   │   └── container.py         # composition root / DI wiring
│   ├── domain/
│   │   ├── enums.py
│   │   ├── geometry.py          # BBox, PageRef
│   │   ├── document.py          # CanonicalDocument + elements
│   │   ├── delta.py             # DeltaChange, DeltaResult
│   │   ├── report.py            # DeltaReport
│   │   ├── chat.py              # ChatMessage, Citation, GroundedAnswer
│   │   └── traces.py            # Trace / Span value objects (optional)
│   ├── ports/
│   │   ├── ingest.py            # FormatAdapter, DocumentStore, FormatDetector
│   │   ├── ocr.py               # OCREngine
│   │   ├── delta.py             # ContentAligner, ChangeClassifier, ConfidenceScorer
│   │   ├── llm.py               # LLMProvider, EmbeddingProvider
│   │   ├── retrieval.py         # Chunker, VectorStore, Retriever
│   │   ├── report.py            # ReportRenderer
│   │   ├── markup.py            # MarkupRenderer (bonus)
│   │   └── observability.py     # Tracer, Metrics, StructuredLogger
│   ├── adapters/
│   │   ├── ingest/              # pdf_native, pdf_scanned, dwg_stub, detector, fs_store
│   │   ├── ocr/                 # tesseract / paddle (later)
│   │   ├── llm/                 # openai, (optional local)
│   │   ├── storage/             # in-memory + filesystem vector/index
│   │   └── observability/       # otel + json logging + file traces
│   ├── services/
│   │   ├── ingest/              # IngestionService
│   │   ├── delta/               # DeltaEngine (orchestrates align/classify/score)
│   │   ├── report/              # ReportService
│   │   ├── chat/                # IndexService, ChatService
│   │   └── markup/              # MarkupService (bonus stub seam)
│   ├── api/
│   │   ├── deps/                # FastAPI dependency providers
│   │   └── routes/              # ingest, delta, chat, health, metrics
│   └── observability/
│       ├── middleware.py        # request-id / correlation
│       └── context.py           # contextvars for correlation id
├── eval/
│   ├── datasets/                # labeled pairs + Q&A JSON
│   ├── metrics/                 # delta_f1, groundedness, correctness
│   └── run_eval.py
├── data/samples/                # 2–3 pairs + PROVENANCE.md
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
└── scripts/
```

**Deliberate divergence from the assignment scaffold:** we split `ports/` vs `adapters/` and keep `domain/` pure. Same responsibilities; clearer test seams.

---

## 4. Canonical representation (the seam)

Everything downstream speaks only `CanonicalDocument`.

```
CanonicalDocument
├── pid: str
├── revision_label: str | None
├── source_format: NativePDF | ScannedPDF | DWG | Unknown
├── metadata: DocumentMetadata
└── pages: list[Page]
        ├── page_number: int
        ├── width, height: float   # points / normalized units
        └── elements: list[DocumentElement]
                ├── element_id: str          # stable within document
                ├── element_type: TEXT | DIMENSION | NOTE | GEOMETRY | TABLE_CELL | BLOCK_REF
                ├── text: str | None
                ├── bbox: BBox               # page-local
                ├── attributes: dict         # layer, style, units, …
                └── confidence: float        # extraction confidence (OCR < 1.0)
```

**Design rules**

- Adapters own format-specific parsing; they never leak PDF/DWG types into services.
- Element IDs are adapter-local but stable across re-ingest of the same bytes (content hash + page + order).
- Geometry is optional; text+bbox is the minimum viable path for PDF pair.
- DWG stub may return empty `elements` with `metadata.stub=True` while still satisfying the type.

---

## 5. Core ports (interfaces)

| Port | Method sketch | Implementors |
|------|---------------|--------------|
| `DocumentStore` | `resolve(pid) → DocumentBytes` | `FilesystemDocumentStore` |
| `FormatDetector` | `detect(bytes, hint?) → SourceFormat` | `MagicFormatDetector` |
| `FormatAdapter` | `supports(format) → bool`; `to_canonical(doc_bytes) → CanonicalDocument` | `NativePdfAdapter`, `ScannedPdfAdapter`, `DwgStubAdapter` |
| `OCREngine` | `recognize(page_image) → list[OCRToken]` | Tesseract/Paddle (later) |
| `ContentAligner` | `align(base, revised) → list[Alignment]` | `EmbeddingAligner` / `HeuristicAligner` |
| `ChangeClassifier` | `classify(alignments) → list[DeltaChange]` | Deterministic rules (+ optional LLM assist) |
| `ConfidenceScorer` | `score(change, evidence) → float` | Rule-based |
| `ReportRenderer` | `render(delta) → DeltaReport` | Markdown+JSON renderer |
| `Chunker` | `chunk(doc \| report) → list[Chunk]` | Sliding / structure-aware |
| `EmbeddingProvider` | `embed(texts) → list[vector]` | OpenAI embeddings |
| `VectorStore` | `upsert` / `search` | In-memory (dev), optional Chroma later |
| `Retriever` | `retrieve(query, sources) → list[RetrievedChunk]` | Hybrid: vector + delta-aware routing |
| `LLMProvider` | `complete(messages, …) → LLMResponse` | `OpenAIProvider` (default) |
| `Tracer` / `Metrics` / `StructuredLogger` | span, counter, JSON log | OTel + stdlib JSON |

LLM never appears inside `FormatAdapter` or the structural delta path by default. Optional LLM assist for classification is behind `ChangeClassifier` and feature-flagged.

---

## 6. Service orchestration

```
IngestionService
  resolve → detect → pick adapter → to_canonical → (optional persist)

DeltaEngine
  align(base, revised) → classify → score → DeltaResult

ReportService
  DeltaResult → DeltaReport (md + json) → indexable artifact

ChatService
  route query → Retriever(PID_A, PID_B, report) → LLM(grounded prompt) → GroundedAnswer
  refuse when retrieval empty / confidence low
```

FastAPI routes call services only. No adapter imports in route modules.

---

## 7. Determinism boundary

| Component | Deterministic? | Notes |
|-----------|----------------|-------|
| Format detection + native PDF extract | Yes | Same bytes → same canonical |
| OCR | Approx | Seed/config pinned; document variance in README |
| Alignment (embedding cosine) | Approx | Model+version pinned in config |
| Structural classify/score | Yes | Pure functions on alignments |
| LLM chat answers | No | Isolated to `LLMProvider`; traced |
| Eval scorecard | Yes for delta metrics; judge LLM optional & labeled |

---

## 8. Observability design

- **Correlation ID** on every HTTP request (`X-Request-ID` or generated UUID) via middleware → `contextvars`.
- **Trace** spans: `ingest.resolve`, `ingest.adapt`, `delta.align`, `delta.classify`, `report.render`, `chat.retrieve`, `chat.llm`.
- **LLM telemetry** on every `LLMProvider.complete`: model, prompt hash, token in/out, estimated cost, latency.
- **Structured JSON logs** with `request_id`, `pid`, `stage`, `error_type`.
- **Metrics** endpoint (`GET /metrics`) + per-run trace JSON under `artifacts/traces/`.
- Choice (to implement later): **OpenTelemetry** + file exporter (no external SaaS required to run). Justify in README; Langfuse optional via env.

---

## 9. Evaluation harness design

```
eval/datasets/
  pairs/
    pair_01/
      base.pdf / revised.pdf
      expected_delta.json      # typed changes with locations
      qa.json                  # [{q, expected_answer, must_cite}]
  …
eval/metrics/
  delta_prf.py                 # precision/recall/F1 on change matching
  chat_judge.py                # correctness + groundedness
eval/run_eval.py               # make eval → scorecard.md + scorecard.json
```

Change matching for P/R: match on `(change_type, page, normalized_text_fingerprint)` with fuzzy location IoU threshold — documented and regression-stable.

---

## 10. Scope cuts (proposed — confirm)

| In scope (depth) | Cut / stub | Why |
|------------------|------------|-----|
| Native PDF + Scanned PDF E2E | — | Highest Applied AI signal (OCR) |
| DWG real adapter seam | Stub returning typed empty/partial | Assignment allows; keep interface honest |
| Deterministic align + classify | Heavy LLM-in-delta | Reproducibility + eval clarity |
| API + CLI chat | Polished SPA | Time; API is enough |
| Markup overlay | Bonus stub interface only until A–D solid | Don’t sacrifice core |
| In-memory vector store | Managed vector DB | Local `make run` reproducibility |

---

## 11. Sample data plan

You already have two P&ID PDFs in `/home/ashutosh/Music/`:

- `Export Gas Compressor-P&ID (1).pdf`
- `Lift Gas compressor-P&ID.pdf`

Plan: treat as Pair A (two related drawings) **or** synthesize Rev A/Rev B by programmatic text edits on one PDF + a photographed/scanned page for OCR path. Provenance documented in `data/samples/PROVENANCE.md` during implementation phase.

---

## 12. What Phase 1 will implement (after approval)

1. Settings + DI container skeleton  
2. Domain models (already drafted)  
3. `NativePdfAdapter` + `ScannedPdfAdapter` + `DwgStubAdapter`  
4. `IngestionService` + basic FastAPI health/ingest routes  
5. Unit tests for adapter contract  

**Stop here until you approve this architecture.**
