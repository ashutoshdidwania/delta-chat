"""Domain enumerations — shared vocabulary from the assignment."""

from __future__ import annotations

from enum import Enum


class SourceFormat(str, Enum):
    NATIVE_PDF = "native_pdf"
    SCANNED_PDF = "scanned_pdf"
    DWG = "dwg"
    UNKNOWN = "unknown"


class ElementType(str, Enum):
    TEXT = "text"
    DIMENSION = "dimension"
    NOTE = "note"
    GEOMETRY = "geometry"
    TABLE_CELL = "table_cell"
    BLOCK_REF = "block_ref"


class DeltaType(str, Enum):
    """Content category on a delta object (assignment vocabulary)."""

    TEXT = "text"
    NOTE = "note"
    DIMENSION = "dimension"
    TABLE = "table"
    GEOMETRY = "geometry"


class ChangeKind(str, Enum):
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    MOVED = "moved"


class AlignmentStatus(str, Enum):
    MATCHED = "matched"
    BASE_ONLY = "base_only"
    REVISED_ONLY = "revised_only"


class MatchKind(str, Enum):
    """Semantic interpretation of an alignment (beyond raw match/unmatch)."""

    IDENTICAL = "identical"
    MODIFIED = "modified"
    MOVED = "moved"
    MOVED_AND_MODIFIED = "moved_and_modified"
    ADDED = "added"
    DELETED = "deleted"


class CitationSource(str, Enum):
    PID_A = "pid_a"
    PID_B = "pid_b"
    DELTA_REPORT = "delta_report"


class LogLevel(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
