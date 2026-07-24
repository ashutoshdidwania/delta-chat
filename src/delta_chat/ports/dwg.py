"""CAD / DWG parsing port — backends are swappable without touching the adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from delta_chat.domain.document import DocumentBytes, TextBlock
from delta_chat.domain.geometry import Geometry


@dataclass
class DwgModelspace:
    """One model/paper space extracted from a CAD drawing."""

    name: str
    is_model: bool = True
    width: float = 1.0
    height: float = 1.0
    text_blocks: list[TextBlock] = field(default_factory=list)
    geometries: list[Geometry] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class DwgExtraction:
    """Format-specific intermediate payload for DWG/DXF adapters."""

    pid: str
    spaces: list[DwgModelspace]
    dxf_version: str | None = None
    layers: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    stub: bool = False
    backend_name: str = "unknown"
    checksum_sha256: str | None = None


class DwgBackend(ABC):
    """
    Pluggable CAD parser.

    New DWG implementations (ODA, LibreDWG, Aspose, …) implement this port
    and are injected into ``DWGAdapter`` — no changes to services or other adapters.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def can_parse(self, document: DocumentBytes) -> bool:
        """Cheap probe — True if this backend believes it can handle the bytes."""

    @abstractmethod
    def parse(self, document: DocumentBytes) -> DwgExtraction:
        """Parse DWG/DXF bytes into a structured extraction payload."""
