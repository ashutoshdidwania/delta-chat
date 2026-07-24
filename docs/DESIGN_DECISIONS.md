# Design decisions (Phase 0)

## D1 — Hexagonal over flat scaffold

Assignment scaffold is a guide. We use `domain / ports / adapters / services / api` so format parsers, LLM clients, and FastAPI never share imports. Survives a 4th format and a 2nd LLM without touching the delta engine.

## D2 — Canonical model is element-centric, not page-image-centric

Each page is a list of typed `DocumentElement`s with optional `BBox`. This supports text/dimension/note alignment for PDFs and leaves room for DWG entities (BLOCK_REF, GEOMETRY) without a second intermediate model.

## D3 — Delta path is deterministic by default

- Align: embeddings optional but version-pinned; primary path uses text+spatial heuristics first, embeddings as secondary signal.
- Classify / score: pure rules on alignments (add/remove/modify/move).
- LLM stays in chat (and optionally behind a feature-flagged classifier later). Rationale: reproducible deltas, meaningful eval P/R/F1, clear answer to “where is the LLM?”.

## D4 — DWG is a real stub, not a comment

`DwgStubAdapter` implements `FormatAdapter`, returns `CanonicalDocument(source_format=DWG, metadata.stub=True)`. IngestionService treats it identically. No `NotImplementedError` leaking into the engine.

## D5 — Prioritize Native PDF + Scanned PDF

Per FAQ, OCR pair shows Applied AI judgment. Your two compressor P&ID PDFs become sample data; we synthesize a scanned variant for OCR. DWG stub satisfies the third-format seam.

## D6 — OpenAI behind `LLMProvider` / `EmbeddingProvider`

Credentials from env only. Composition root selects provider. Local models can plug in later without chat service changes.

## D7 — Observability: OpenTelemetry + JSON logs + file traces

No SaaS required for `make run`. Traces written under `artifacts/traces/{request_id}.json`. Optional Langfuse via env later. Failures recorded on spans, never swallowed.

## D8 — In-memory vector store for v1

Reproducible offline demos and eval. Interface allows Chroma/pgvector later.

## D9 — FastAPI is a thin adapter

Routes → services via DI. Business rules live in services; HTTP schemas are separate from domain models (mapping at boundary).

## D10 — Explicit scope cuts

| Cut | Reason |
|-----|--------|
| Full DWG parser | Time; stub seam is accepted |
| Pixel/geometry-heavy CAD diff | Depth on text/dimension/notes first |
| Polished web UI | API + simple CLI chat |
| Markup overlay | Bonus after A–D green |
| Multi-tenant auth | Out of assignment scope |

## D11 — Package layout name

Python package: `delta_chat` under `src/` (src-layout). Import path stable for tests and Docker.
