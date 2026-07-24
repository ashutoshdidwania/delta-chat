"""In-memory comparison session store for API workflows (TTL + capacity cap)."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from delta_chat.domain.delta import DeltaResult
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.report import DeltaReport
from delta_chat.services.chat.index import RetrievalIndex


@dataclass
class ComparisonSession:
    comparison_id: str
    base_pid: str
    revised_pid: str
    report_id: str
    base_doc: CanonicalDocument
    revised_doc: CanonicalDocument
    delta: DeltaResult
    report: DeltaReport
    index: RetrievalIndex
    created_at: float = 0.0

    # Backward-compatible aliases used by older call sites / tests.
    @property
    def doc_a(self) -> CanonicalDocument:
        return self.base_doc

    @property
    def doc_b(self) -> CanonicalDocument:
        return self.revised_doc


class ComparisonStore:
    """
    Thread-safe in-memory store for compare → chat → report sessions.

    Evicts by TTL and max capacity (LRU) to bound memory (each session holds a FAISS index).
    """

    def __init__(
        self,
        *,
        ttl_seconds: int = 3600,
        max_sessions: int = 64,
    ) -> None:
        self._ttl = max(60, ttl_seconds)
        self._max = max(1, max_sessions)
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, ComparisonSession] = OrderedDict()
        self._by_report: dict[str, str] = {}

    def put(self, session: ComparisonSession) -> None:
        with self._lock:
            self._purge_locked()
            if not session.created_at:
                session.created_at = time.time()
            # Replace existing
            if session.comparison_id in self._sessions:
                old = self._sessions.pop(session.comparison_id)
                self._by_report.pop(old.report_id, None)
            while len(self._sessions) >= self._max:
                self._evict_oldest_locked()
            self._sessions[session.comparison_id] = session
            self._sessions.move_to_end(session.comparison_id)
            self._by_report[session.report_id] = session.comparison_id

    def get(self, comparison_id: str) -> ComparisonSession | None:
        with self._lock:
            self._purge_locked()
            session = self._sessions.get(comparison_id)
            if session is None:
                return None
            self._sessions.move_to_end(comparison_id)
            return session

    def get_by_report(self, report_id: str) -> ComparisonSession | None:
        with self._lock:
            self._purge_locked()
            cid = self._by_report.get(report_id)
            if not cid:
                return None
            return self.get(cid)

    def delete(self, comparison_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(comparison_id, None)
            if session is None:
                return False
            self._by_report.pop(session.report_id, None)
            return True

    def list_ids(self) -> list[str]:
        with self._lock:
            self._purge_locked()
            return list(self._sessions.keys())

    def _purge_locked(self) -> None:
        now = time.time()
        expired = [
            cid
            for cid, s in self._sessions.items()
            if (now - (s.created_at or now)) > self._ttl
        ]
        for cid in expired:
            session = self._sessions.pop(cid, None)
            if session:
                self._by_report.pop(session.report_id, None)

    def _evict_oldest_locked(self) -> None:
        if not self._sessions:
            return
        cid, session = self._sessions.popitem(last=False)
        self._by_report.pop(session.report_id, None)
