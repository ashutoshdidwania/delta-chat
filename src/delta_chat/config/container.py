"""Composition root — wires adapters into ports for dependency injection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from delta_chat.adapters.embeddings.hashing import HashingEmbeddingProvider
from delta_chat.adapters.embeddings.sentence_transformers import (
    SentenceTransformerEmbeddingProvider,
)
from delta_chat.adapters.ingest.dwg import create_stub_dwg_adapter
from delta_chat.adapters.ingest.native_pdf import NativePDFAdapter
from delta_chat.adapters.ingest.registry import AdapterRegistry
from delta_chat.adapters.ingest.scanned_pdf import ScannedPDFAdapter
from delta_chat.adapters.llm.factory import create_llm_provider
from delta_chat.adapters.storage.faiss_store import FaissVectorStore
from delta_chat.adapters.storage.filesystem import FilesystemDocumentStore
from delta_chat.config.settings import Settings, get_settings
from delta_chat.observability.setup import setup_observability, wrap_llm
from delta_chat.observability.trace_store import TraceStore
from delta_chat.ports.llm import EmbeddingProvider, LLMProvider, LLMProviderName
from delta_chat.ports.observability import Metrics, StructuredLogger, Tracer
from delta_chat.services.chat.grounded import GroundedChatService
from delta_chat.services.chat.index import RetrievalIndex
from delta_chat.services.delta.aligner import AlignmentEngine
from delta_chat.services.delta.engine import DeltaEngine
from delta_chat.services.delta.report import DeltaReportGenerator
from delta_chat.services.pipeline.compare import ComparePipeline
from delta_chat.services.pipeline.sessions import ComparisonStore

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """
    Composition root for the API and CLI.

    FastAPI dependencies resolve services from here — business routes never
    construct vendor SDK clients or adapters directly.
    """

    settings: Settings
    document_store: FilesystemDocumentStore = field(init=False)
    registry: AdapterRegistry = field(init=False)
    llm: LLMProvider = field(init=False)
    embedder: EmbeddingProvider = field(init=False)
    sessions: ComparisonStore = field(init=False)
    aligner: AlignmentEngine = field(init=False)
    delta_engine: DeltaEngine = field(init=False)
    report_generator: DeltaReportGenerator = field(init=False)
    pipeline: ComparePipeline = field(init=False)
    tracer: Tracer = field(init=False)
    metrics: Metrics = field(init=False)
    slog: StructuredLogger = field(init=False)
    trace_store: TraceStore = field(init=False)

    def __post_init__(self) -> None:
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.traces_dir.mkdir(parents=True, exist_ok=True)

        self.tracer, self.metrics, self.slog, self.trace_store = setup_observability(
            traces_dir=self.settings.traces_dir,
            service_name=self.settings.app_name,
            max_trace_files=self.settings.trace_retention_files,
        )

        self.document_store = FilesystemDocumentStore(root=self.settings.upload_dir)
        self.registry = AdapterRegistry(
            [
                NativePDFAdapter(self.document_store),
                ScannedPDFAdapter(self.document_store, prefer_ocrmypdf=False),
                create_stub_dwg_adapter(self.document_store),
            ]
        )
        raw_llm = self._build_llm()
        self.llm = wrap_llm(raw_llm, tracer=self.tracer, metrics=self.metrics)
        self.embedder = self._build_embedder()
        self.sessions = ComparisonStore(
            ttl_seconds=self.settings.session_ttl_seconds,
            max_sessions=self.settings.max_sessions,
        )
        self.aligner = AlignmentEngine()
        self.delta_engine = DeltaEngine()
        self.report_generator = DeltaReportGenerator()
        self.pipeline = ComparePipeline(
            store=self.document_store,
            registry=self.registry,
            aligner=self.aligner,
            delta_engine=self.delta_engine,
            report_generator=self.report_generator,
            sessions=self.sessions,
            index_factory=self.build_retrieval_index,
            tracer=self.tracer,
            max_upload_bytes=self.settings.max_upload_bytes,
        )

    def build_retrieval_index(self) -> RetrievalIndex:
        store = FaissVectorStore(dimensions=self.embedder.dimensions)
        return RetrievalIndex(embedder=self.embedder, store=store)

    def grounded_chat_for(self, index: RetrievalIndex) -> GroundedChatService:
        return GroundedChatService(index, self.llm, tracer=self.tracer)

    def _build_llm(self) -> LLMProvider:
        settings = self.settings
        provider = settings.llm_provider
        api_key = _api_key_for(provider, settings)
        kwargs: dict = {
            "provider": provider,
            "api_key": api_key,
            "logger_": logger,
        }
        if settings.llm_model:
            kwargs["model"] = settings.llm_model
        if provider is LLMProviderName.OPENAI:
            kwargs["base_url"] = settings.openai_base_url
            kwargs["organization"] = settings.openai_org_id
            kwargs["default_temperature"] = settings.llm_temperature
            kwargs["default_max_tokens"] = settings.llm_max_tokens
        return create_llm_provider(**kwargs)

    def _build_embedder(self) -> EmbeddingProvider:
        backend = (self.settings.embedding_backend or "hashing").lower()
        if backend in {"sentence-transformers", "st", "sentence_transformers"}:
            try:
                return SentenceTransformerEmbeddingProvider(
                    model_name=self.settings.embedding_model,
                    logger_=logger,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "embedder.sentence_transformers_unavailable",
                    extra={"error": str(exc)},
                )
                if self.settings.embedding_fail_fast:
                    raise RuntimeError(
                        "sentence-transformers required but unavailable"
                    ) from exc
        return HashingEmbeddingProvider(dimensions=self.settings.embedding_dimensions)


def build_container(settings: Settings | None = None) -> Container:
    return Container(settings=settings or get_settings())


def _api_key_for(provider: LLMProviderName, settings: Settings) -> str | None:
    if provider is LLMProviderName.OPENAI:
        return settings.openai_api_key
    if provider is LLMProviderName.CLAUDE:
        return settings.anthropic_api_key
    if provider is LLMProviderName.GEMINI:
        return settings.google_api_key
    return None
