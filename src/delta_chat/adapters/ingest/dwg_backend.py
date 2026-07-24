"""DWG/DXF backend implementations (stub + optional ezdxf)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import logging
import re
from typing import Any

from delta_chat.adapters.ingest.exceptions import ExtractionError
from delta_chat.domain.document import (
    Confidence,
    ConfidenceSource,
    DocumentBytes,
    TextBlock,
    TextRole,
)
from delta_chat.domain.enums import ElementType
from delta_chat.domain.geometry import (
    BBox,
    CoordinateUnit,
    Geometry,
    GeometryKind,
    Point2D,
)
from delta_chat.ports.dwg import DwgBackend, DwgExtraction, DwgModelspace

logger = logging.getLogger(__name__)

# AutoCAD DWG files begin with a version sentinel, e.g. AC1015, AC1032.
_DWG_VERSION_RE = re.compile(rb"^AC\d{4}")


def ezdxf_available() -> bool:
    return importlib.util.find_spec("ezdxf") is not None


def looks_like_dwg(content: bytes, filename: str | None = None) -> bool:
    if filename:
        lower = filename.lower()
        if lower.endswith(".dwg") or lower.endswith(".dxf"):
            return True
    if _DWG_VERSION_RE.match(content[:6] if len(content) >= 6 else content):
        return True
    # ASCII DXF often starts with a group-code "0" section header.
    head = content.lstrip()[:64].upper()
    if head.startswith(b"0") and b"SECTION" in head:
        return True
    return False


class DwgBackendNotImplementedError(NotImplementedError):
    """Raised by stub backends when a real CAD parse is requested."""


class StubDwgBackend(DwgBackend):
    """
    Real seam, intentionally incomplete body.

    Modes
    -----
    stub_document (default)
        Returns an empty typed ``DwgExtraction`` with ``stub=True`` so the
        pipeline and eval harness keep running.
    raise_
        Raises ``DwgBackendNotImplementedError`` (a ``NotImplementedError``)
        to make the missing implementation obvious in tests / CI.
    """

    def __init__(self, *, mode: str = "stub_document", logger_: logging.Logger | None = None) -> None:
        if mode not in {"stub_document", "raise"}:
            raise ValueError("mode must be 'stub_document' or 'raise'")
        self._mode = mode
        self._log = logger_ or logger

    @property
    def name(self) -> str:
        return f"stub[{self._mode}]"

    def can_parse(self, document: DocumentBytes) -> bool:
        return looks_like_dwg(document.content, document.filename)

    def parse(self, document: DocumentBytes) -> DwgExtraction:
        self._log.warning(
            "dwg.stub_parse",
            extra={"pid": document.pid, "mode": self._mode, "backend": self.name},
        )
        if self._mode == "raise":
            raise DwgBackendNotImplementedError(
                "StubDwgBackend cannot parse DWG/DXF. Inject EzdxfDwgBackend "
                "or another DwgBackend implementation."
            )
        return DwgExtraction(
            pid=document.pid,
            spaces=[
                DwgModelspace(
                    name="Model",
                    is_model=True,
                    width=1.0,
                    height=1.0,
                )
            ],
            layers=[],
            metadata={
                "stub": True,
                "filename": document.filename,
                "note": "DWG parse not implemented — replace StubDwgBackend",
            },
            stub=True,
            backend_name=self.name,
            checksum_sha256=hashlib.sha256(document.content).hexdigest(),
        )


class EzdxfDwgBackend(DwgBackend):
    """
    ezdxf-backed parser.

    * DXF: read directly from bytes.
    * DWG: attempt ``ezdxf.addons.odafc`` when available; otherwise raise a
      clear ``ExtractionError`` (callers may fall back to stub via factory).
    """

    def __init__(self, *, logger_: logging.Logger | None = None) -> None:
        if not ezdxf_available():
            raise RuntimeError("ezdxf is not installed")
        self._log = logger_ or logger

    @property
    def name(self) -> str:
        return "ezdxf"

    def can_parse(self, document: DocumentBytes) -> bool:
        return looks_like_dwg(document.content, document.filename)

    def parse(self, document: DocumentBytes) -> DwgExtraction:
        import ezdxf

        self._log.info("ezdxf.parse.start", extra={"pid": document.pid})
        try:
            doc = self._open_drawing(document, ezdxf)
        except Exception as exc:  # noqa: BLE001
            self._log.exception("ezdxf.parse.failed", extra={"pid": document.pid})
            raise ExtractionError(f"ezdxf failed for pid={document.pid!r}: {exc}") from exc

        spaces = [self._extract_space(doc.modelspace(), name="Model", is_model=True)]
        for layout in doc.layouts:
            layout_name = str(layout.name)
            if layout_name.lower() == "model":
                continue
            spaces.append(self._extract_space(layout, name=layout_name, is_model=False))

        layers = [layer.dxf.name for layer in doc.layers]
        extraction = DwgExtraction(
            pid=document.pid,
            spaces=spaces,
            dxf_version=str(getattr(doc, "dxfversion", None)),
            layers=layers,
            metadata={
                "filename": document.filename,
                "entity_count": sum(
                    len(s.text_blocks) + len(s.geometries) for s in spaces
                ),
            },
            stub=False,
            backend_name=self.name,
            checksum_sha256=hashlib.sha256(document.content).hexdigest(),
        )
        self._log.info(
            "ezdxf.parse.done",
            extra={
                "pid": document.pid,
                "spaces": len(spaces),
                "layers": len(layers),
            },
        )
        return extraction

    def _open_drawing(self, document: DocumentBytes, ezdxf: Any) -> Any:
        filename = (document.filename or "").lower()
        is_dwg = filename.endswith(".dwg") or bool(
            _DWG_VERSION_RE.match(document.content[:6] if len(document.content) >= 6 else b"")
        )
        if is_dwg and not filename.endswith(".dxf"):
            return self._open_dwg(document, ezdxf)
        text = document.content.decode("utf-8", errors="ignore")
        return ezdxf.read(io.StringIO(text))

    def _open_dwg(self, document: DocumentBytes, ezdxf: Any) -> Any:
        # Binary DWG requires ODA File Converter via ezdxf.addons.odafc.
        try:
            from ezdxf.addons import odafc
        except Exception as exc:  # noqa: BLE001
            raise ExtractionError(
                "Binary DWG requires ezdxf.addons.odafc (ODA File Converter). "
                "Provide DXF or install ODA, or use StubDwgBackend."
            ) from exc

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory(prefix="delta_dwg_") as tmp:
            src = Path(tmp) / "input.dwg"
            src.write_bytes(document.content)
            return odafc.readfile(str(src))

    def _extract_space(self, space: Any, *, name: str, is_model: bool) -> DwgModelspace:
        text_blocks: list[TextBlock] = []
        geometries: list[Geometry] = []
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")

        for idx, entity in enumerate(space):
            dxftype = entity.dxftype()
            try:
                if dxftype in {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}:
                    block, bounds = self._text_entity(entity, idx)
                    text_blocks.append(block)
                    min_x, min_y, max_x, max_y = _expand(min_x, min_y, max_x, max_y, bounds)
                elif dxftype in {"LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "ARC", "SPLINE"}:
                    geom, bounds = self._geom_entity(entity, idx)
                    geometries.append(geom)
                    min_x, min_y, max_x, max_y = _expand(min_x, min_y, max_x, max_y, bounds)
            except Exception as exc:  # noqa: BLE001 — skip malformed entities
                self._log.debug(
                    "ezdxf.entity_skipped",
                    extra={"type": dxftype, "error": str(exc)},
                )

        if min_x == float("inf"):
            width, height = 1.0, 1.0
        else:
            width = max(1.0, max_x - min_x)
            height = max(1.0, max_y - min_y)

        return DwgModelspace(
            name=name,
            is_model=is_model,
            width=width,
            height=height,
            text_blocks=text_blocks,
            geometries=geometries,
            attributes={"origin": "ezdxf"},
        )

    def _text_entity(self, entity: Any, idx: int) -> tuple[TextBlock, tuple[float, float, float, float]]:
        text = ""
        if hasattr(entity, "plain_text"):
            text = entity.plain_text()
        elif entity.dxf.hasattr("text"):
            text = str(entity.dxf.text)
        text = (text or "").strip()
        insert = getattr(entity.dxf, "insert", None)
        x = float(insert.x) if insert is not None else 0.0
        y = float(insert.y) if insert is not None else 0.0
        height = float(getattr(entity.dxf, "height", 1.0) or 1.0)
        width = max(height, len(text) * height * 0.6)
        # CAD Y often grows upward; canonicalize to top-left style by flipping later in adapter if needed.
        bbox = BBox(
            x0=x,
            y0=y,
            x1=x + width,
            y1=y + height,
            unit=CoordinateUnit.POINT,
            confidence=1.0,
        )
        block = TextBlock(
            block_id=f"dwg-t{idx}",
            text=text or f"[{entity.dxftype()}]",
            bbox=bbox,
            role=TextRole.PLAIN,
            element_type=ElementType.TEXT,
            reading_order=idx,
            confidence=Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT),
            attributes={
                "layer": getattr(entity.dxf, "layer", None),
                "dxftype": entity.dxftype(),
            },
        )
        return block, (bbox.x0, bbox.y0, bbox.x1, bbox.y1)

    def _geom_entity(self, entity: Any, idx: int) -> tuple[Geometry, tuple[float, float, float, float]]:
        dxftype = entity.dxftype()
        points: list[Point2D] = []
        kind = GeometryKind.OTHER
        center = None
        radius = None

        if dxftype == "LINE":
            kind = GeometryKind.LINE
            start, end = entity.dxf.start, entity.dxf.end
            points = [Point2D(x=float(start.x), y=float(start.y)), Point2D(x=float(end.x), y=float(end.y))]
        elif dxftype in {"LWPOLYLINE", "POLYLINE"}:
            kind = GeometryKind.POLYLINE
            try:
                for x, y, *_ in entity.get_points("xy"):
                    points.append(Point2D(x=float(x), y=float(y)))
            except Exception:  # noqa: BLE001
                pass
        elif dxftype == "CIRCLE":
            kind = GeometryKind.CIRCLE
            c = entity.dxf.center
            center = Point2D(x=float(c.x), y=float(c.y))
            radius = float(entity.dxf.radius)
            points = [center]
        elif dxftype == "ARC":
            kind = GeometryKind.ARC
            c = entity.dxf.center
            center = Point2D(x=float(c.x), y=float(c.y))
            radius = float(entity.dxf.radius)
            points = [center]

        xs = [p.x for p in points]
        ys = [p.y for p in points]
        if center is not None and radius is not None:
            xs.extend([center.x - radius, center.x + radius])
            ys.extend([center.y - radius, center.y + radius])
        if not xs:
            xs, ys = [0.0], [0.0]
        bbox = BBox(
            x0=min(xs),
            y0=min(ys),
            x1=max(xs),
            y1=max(ys),
            unit=CoordinateUnit.POINT,
            confidence=1.0,
        )
        geom = Geometry(
            geometry_id=f"dwg-g{idx}",
            kind=kind,
            bbox=bbox,
            points=points,
            center=center,
            radius=radius,
            layer=str(getattr(entity.dxf, "layer", "") or None),
            confidence=1.0,
            attributes={"dxftype": dxftype},
        )
        return geom, (bbox.x0, bbox.y0, bbox.x1, bbox.y1)


def build_dwg_backend(
    *,
    prefer_ezdxf: bool = True,
    stub_mode: str = "stub_document",
    logger_: logging.Logger | None = None,
) -> DwgBackend:
    """
    Factory used by the composition root.

    Prefer ezdxf when installed; otherwise return the stub backend.
    Swapping backends later = change this factory / DI binding only.
    """
    log = logger_ or logger
    if prefer_ezdxf and ezdxf_available():
        try:
            return EzdxfDwgBackend(logger_=log)
        except Exception as exc:  # noqa: BLE001
            log.warning("ezdxf.init_failed", extra={"error": str(exc)})
    return StubDwgBackend(mode=stub_mode, logger_=log)


def _expand(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bounds
    return min(min_x, x0), min(min_y, y0), max(max_x, x1), max(max_y, y1)
