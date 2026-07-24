# Sample data provenance

This folder holds document pairs used for demos and manual testing.

| Pair | Formats | Provenance |
|------|---------|------------|
| Compressor P&ID (local) | Native PDF | Candidate-provided engineering P&IDs under `~/Music/*.pdf` — **not committed** (size / IP). Copy into this folder for demos. |
| Eval synthetic pairs | Canonical JSON | `eval/datasets/*.json` — synthetic text/notes/dimensions for regression; not derived from customer drawings. |
| Scanned variant | Scanned PDF | Synthesize by rasterizing a native PDF page (print-to-PDF / image embed) when exercising OCR. |
| DWG | Stub / DXF | Adapter seam validated with stub backend; optional `ezdxf` for DXF bytes. |

## Recommended local demo files

If available on the review machine:

- `Export Gas Compressor-P&ID (1).pdf`
- `Lift Gas compressor-P&ID.pdf`

Upload both via `POST /upload`, then `POST /compare`.

Do **not** commit large binaries or customer drawings without explicit clearance.
