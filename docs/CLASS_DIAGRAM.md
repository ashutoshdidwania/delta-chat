# Class diagram

Mermaid view of domain + ports + services. Adapters implement ports; services depend only on ports.

```mermaid
classDiagram
    direction TB

    %% ===== DOMAIN =====
    class SourceFormat {
        <<enumeration>>
        NATIVE_PDF
        SCANNED_PDF
        DWG
        UNKNOWN
    }

    class ElementType {
        <<enumeration>>
        TEXT
        DIMENSION
        NOTE
        GEOMETRY
        TABLE_CELL
        BLOCK_REF
    }

    class ChangeKind {
        <<enumeration>>
        ADDED
        REMOVED
        MODIFIED
        MOVED
    }

    class BBox {
        x0: float
        y0: float
        x1: float
        y1: float
    }

    class DocumentBytes {
        pid: str
        content: bytes
        filename: str
        content_type: str
        revision_label: str
    }

    class DocumentElement {
        element_id: str
        element_type: ElementType
        text: str
        bbox: BBox
        attributes: dict
        confidence: float
    }

    class Page {
        page_number: int
        width: float
        height: float
        elements: list~DocumentElement~
    }

    class CanonicalDocument {
        pid: str
        revision_label: str
        source_format: SourceFormat
        metadata: dict
        pages: list~Page~
    }

    class Alignment {
        base_element_id: str
        revised_element_id: str
        score: float
        status: MATCHED|BASE_ONLY|REVISED_ONLY
    }

    class DeltaChange {
        change_id: str
        kind: ChangeKind
        element_type: ElementType
        description: str
        location_page: int
        location_bbox: BBox
        base_ref: str
        revised_ref: str
        confidence: float
    }

    class DeltaResult {
        base_pid: str
        revised_pid: str
        changes: list~DeltaChange~
        summary_counts: dict
    }

    class DeltaReport {
        result: DeltaResult
        markdown: str
        json_payload: dict
    }

    class Citation {
        source: PID_A|PID_B|DELTA_REPORT
        pid: str
        page: int
        bbox: BBox
        change_id: str
        excerpt: str
    }

    class GroundedAnswer {
        answer: str
        citations: list~Citation~
        grounded: bool
        refusal_reason: str
    }

    CanonicalDocument "1" *-- "*" Page
    Page "1" *-- "*" DocumentElement
    DocumentElement *-- BBox
    DeltaResult "1" *-- "*" DeltaChange
    DeltaReport *-- DeltaResult
    GroundedAnswer *-- "*" Citation

    %% ===== PORTS =====
    class DocumentStore {
        <<interface>>
        +resolve(pid) DocumentBytes
        +put(pid, bytes, meta) void
    }

    class FormatDetector {
        <<interface>>
        +detect(doc: DocumentBytes) SourceFormat
    }

    class FormatAdapter {
        <<interface>>
        +supports(fmt: SourceFormat) bool
        +to_canonical(doc: DocumentBytes) CanonicalDocument
    }

    class OCREngine {
        <<interface>>
        +recognize(image_bytes, page_number) list~OCRToken~
    }

    class ContentAligner {
        <<interface>>
        +align(base, revised) list~Alignment~
    }

    class ChangeClassifier {
        <<interface>>
        +classify(alignments, base, revised) list~DeltaChange~
    }

    class ConfidenceScorer {
        <<interface>>
        +score(change, evidence) float
    }

    class ReportRenderer {
        <<interface>>
        +render(delta: DeltaResult) DeltaReport
    }

    class Chunker {
        <<interface>>
        +chunk_document(doc) list~Chunk~
        +chunk_report(report) list~Chunk~
    }

    class EmbeddingProvider {
        <<interface>>
        +embed(texts) list~vector~
    }

    class VectorStore {
        <<interface>>
        +upsert(chunks) void
        +search(vector, filters, k) list~RetrievedChunk~
    }

    class Retriever {
        <<interface>>
        +retrieve(query, sources) list~RetrievedChunk~
    }

    class LLMProvider {
        <<interface>>
        +complete(messages, **opts) LLMResponse
    }

    class Tracer {
        <<interface>>
        +start_span(name, attrs) Span
    }

    class Metrics {
        <<interface>>
        +increment(name, tags)
        +histogram(name, value, tags)
    }

    class StructuredLogger {
        <<interface>>
        +log(level, message, **fields)
    }

    class MarkupRenderer {
        <<interface>>
        +render(doc, delta) bytes
    }

    %% ===== SERVICES =====
    class IngestionService {
        +ingest(pid) CanonicalDocument
    }

    class DeltaEngine {
        +compute(base, revised) DeltaResult
    }

    class ReportService {
        +build(delta) DeltaReport
    }

    class IndexService {
        +index_pair(base, revised, report) void
    }

    class ChatService {
        +ask(session_id, question) GroundedAnswer
    }

    IngestionService --> DocumentStore
    IngestionService --> FormatDetector
    IngestionService --> FormatAdapter
    IngestionService --> Tracer

    DeltaEngine --> ContentAligner
    DeltaEngine --> ChangeClassifier
    DeltaEngine --> ConfidenceScorer
    DeltaEngine --> Tracer

    ReportService --> ReportRenderer

    IndexService --> Chunker
    IndexService --> EmbeddingProvider
    IndexService --> VectorStore

    ChatService --> Retriever
    ChatService --> LLMProvider
    ChatService --> Tracer
    ChatService --> Metrics

    %% ===== ADAPTERS (planned) =====
    class NativePdfAdapter
    class ScannedPdfAdapter
    class DwgStubAdapter
    class OpenAILLMProvider
    class OpenAIEmbeddingProvider
    class InMemoryVectorStore
    class TesseractOCREngine
    class FilesystemDocumentStore
    class OTelTracer

    FormatAdapter <|.. NativePdfAdapter
    FormatAdapter <|.. ScannedPdfAdapter
    FormatAdapter <|.. DwgStubAdapter
    ScannedPdfAdapter --> OCREngine
    OCREngine <|.. TesseractOCREngine
    LLMProvider <|.. OpenAILLMProvider
    EmbeddingProvider <|.. OpenAIEmbeddingProvider
    VectorStore <|.. InMemoryVectorStore
    DocumentStore <|.. FilesystemDocumentStore
    Tracer <|.. OTelTracer
```

## Dependency rule

```
api → services → ports ← adapters
              ↘ domain ↗
```

Adapters and API never import each other. Domain imports nothing from the rest of the package.
