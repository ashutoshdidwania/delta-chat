"""Load labeled eval cases from ``eval/datasets/``."""

from __future__ import annotations

import json
from pathlib import Path

from delta_chat.eval.models import EvalCase


def default_dataset_dir() -> Path:
    """Repo ``eval/datasets`` (walk up from this package if needed)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "eval" / "datasets"
        if candidate.is_dir():
            return candidate
    return Path("eval/datasets")


def load_cases(dataset_dir: Path | str | None = None) -> list[EvalCase]:
    root = Path(dataset_dir) if dataset_dir else default_dataset_dir()
    if not root.exists():
        raise FileNotFoundError(f"Eval dataset directory not found: {root}")

    cases: list[EvalCase] = []
    # Prefer manifest listing; else load every *.json (except README).
    manifest = root / "manifest.json"
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        files = payload.get("cases", [])
        paths = [root / name for name in files]
    else:
        paths = sorted(p for p in root.glob("*.json") if p.name != "manifest.json")

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Eval case file missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        cases.append(EvalCase.model_validate(data))
    if not cases:
        raise ValueError(f"No eval cases found under {root}")
    return cases
