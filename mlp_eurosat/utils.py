from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import Module


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: str | Path, model: Module, metadata: dict[str, Any]) -> None:
    state = model.state_dict()
    arrays = {name: value.astype(np.float32) for name, value in state.items()}
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
    np.savez_compressed(path, **arrays)


def load_checkpoint(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    bundle = np.load(path, allow_pickle=False)
    metadata = json.loads(str(bundle["metadata_json"].item()))
    state = {name: bundle[name].astype(np.float32) for name in bundle.files if name != "metadata_json"}
    return state, metadata
