# Data flow

## A. Ingest → Canonical

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant API as FastAPI
    participant Ing as IngestionService
    participant Store as DocumentStore
    participant Det as FormatDetector
    participant Ad as FormatAdapter
    participant OCR as OCREngine
    participant Trace as Tracer

    Client->>API: POST /ingest {pid} or upload
    API->>Trace: start span ingest
    API->>Ing: ingest(pid)
    Ing->>Store: resolve(pid)
    Store-->>Ing: DocumentBytes
    Ing->>Det: detect(bytes)
    Det-->>Ing: SourceFormat
    Ing->>Ad: to_canonical(bytes)
    alt Scanned PDF
        Ad->>OCR: recognize(page images)
        OCR-->>Ad: tokens + bboxes
    end
    Ad-->>Ing: CanonicalDocument
    Ing-->>API: CanonicalDocument
    API->>Trace: end span
    API-->>Client: {pid, pages, format, element_count}
```

## B. Delta → Report

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant API as FastAPI
    participant DE as DeltaEngine
    participant Align as ContentAligner
    participant Cls as ChangeClassifier
    participant Conf as ConfidenceScorer
    participant Rep as ReportService
    participant Rend as ReportRenderer
    participant Idx as IndexService

    Client->>API: POST /delta {base_pid, revised_pid}
    API->>DE: compute(canonical_a, canonical_b)
    DE->>Align: align(a, b)
    Align-->>DE: Alignments
    DE->>Cls: classify(alignments, a, b)
    Cls-->>DE: DeltaChanges (unscored)
    DE->>Conf: score each change
    Conf-->>DE: confidences
    DE-->>API: DeltaResult
    API->>Rep: build(result)
    Rep->>Rend: render(result)
    Rend-->>Rep: DeltaReport (md + json)
    API->>Idx: index_pair(a, b, report)
    API-->>Client: report summary + download links
```

## C. Grounded chat

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant API as FastAPI
    participant Chat as ChatService
    participant Ret as Retriever
    participant VS as VectorStore
    participant LLM as LLMProvider
    participant Trace as Tracer

    User->>API: POST /chat {session_id, question}
    API->>Trace: start span chat
    API->>Chat: ask(question)
    Chat->>Ret: retrieve(question, sources=[A,B,report])
    Ret->>VS: search(embedding, filters)
    VS-->>Ret: top-k chunks
    Ret-->>Chat: RetrievedChunk[] + citations candidates
    alt insufficient evidence
        Chat-->>API: GroundedAnswer(grounded=false, refusal)
    else evidence present
        Chat->>LLM: complete(system+context+question)
        LLM-->>Chat: LLMResponse (tokens/cost traced)
        Chat-->>API: GroundedAnswer + Citations
    end
    API->>Trace: end span
    API-->>User: answer + citations
```

## D. End-to-end pipeline (single command)

```text
PIDs ──► Ingest(A) ──► CanonicalA ─┐
                                   ├─► DeltaEngine ──► DeltaResult ──► Report ──► Index
PIDs ──► Ingest(B) ──► CanonicalB ─┘                                      │
                                                                          ▼
                                                              Chat loop (RAG + citations)
                                                                          │
                                                                          ▼
                                                              Traces + metrics + logs
```

## E. Eval flow

```text
labeled pair ──► pipeline (ingest+delta+chat) ──► predictions
ground truth ──► metrics (delta P/R/F1, groundedness, correctness)
             ──► scorecard.json + scorecard.md (+ failure table)
```
