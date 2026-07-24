# Evaluation datasets

Labeled document pairs (canonical JSON) with expected deltas and Q&A.

| Case | What it exercises |
|------|-------------------|
| `pump_sheet_rev` | Dimension modify, note delete, valve add; **known hard** near-identical tag suffix |
| `transmitter_retag` | Clear retag + moved note; grounded chat citations / refusal sibling on other case |

Offline eval uses the real AlignmentEngine + DeltaEngine and a **scripted LLM** so `make eval` needs no API key and stays regression-comparable.
