"""Checkpoint discovery, SHA-256 deduplication, and baseline resolution."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from docuparse.config import EvalConfig

SKIP_WEIGHT_NAMES = frozenset(
    {"yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt", "last.pt"}
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_checkpoints(search_roots: Iterable[Path]) -> list[Path]:
    """Find unique trained .pt checkpoints under search_roots, ignoring base/epoch/last weights."""
    candidates: list[Path] = []
    seen_hashes: set[str] = set()

    for root in search_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.pt")):
            if path.name in SKIP_WEIGHT_NAMES or path.name.startswith("epoch"):
                continue
            file_hash = sha256_file(path)
            if file_hash not in seen_hashes:
                seen_hashes.add(file_hash)
                candidates.append(path)

    return candidates


def _derive_model_label(path: Path, index: int, total_candidates: int) -> str:
    if path.name != "best.pt":
        return path.stem
    label = path.parent.parent.name if path.parent.name == "weights" else path.parent.name
    if label in ("working", "output_bundle", ""):
        return f"doclayout_y11s_{index + 1}" if total_candidates > 1 else "doclayout_y11s_v1"
    return label


def resolve_models(cfg: EvalConfig, search_roots: Iterable[Path]) -> dict[str, str]:
    """Build ordered {display_name: checkpoint_path} mapping for evaluation."""
    models: dict[str, str] = {name: str(path) for name, path in cfg.models.items()}

    if not models:
        discovered = discover_checkpoints(search_roots)
        chosen = [p for p in discovered if p.name != cfg.baseline_filename]
        for idx, path in enumerate(chosen):
            label = _derive_model_label(path, idx, len(chosen))
            if label in models:
                label = f"{label}_{idx + 1}"
            models[label] = str(path)

    if cfg.include_public_baseline:
        from huggingface_hub import hf_hub_download

        baseline_pt = hf_hub_download(
            repo_id=cfg.baseline_repo_id, filename=cfg.baseline_filename
        )
        models[cfg.baseline_display_name] = baseline_pt

    if not models:
        raise RuntimeError(
            "No models found. Attach/provide a trained checkpoint or pass --model name=path."
        )
    return models
