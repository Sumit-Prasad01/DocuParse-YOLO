"""YOLO11 training orchestration with DDP support and document-safe augmentations."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from docuparse.config import TrainConfig
from docuparse.env import detect_gpu_count, disable_external_loggers, select_train_device


def resolve_batch_size(cfg: TrainConfig, n_gpus: int | None = None) -> int:
    """Return configured batch size or default (16 for >=2 GPUs, 8 otherwise)."""
    if cfg.batch is not None:
        return cfg.batch
    gpu_count = detect_gpu_count() if n_gpus is None else n_gpus
    return 16 if gpu_count >= 2 else 8


def train_model(cfg: TrainConfig, data_yaml: Path, runs_dir: Path) -> Path:
    """Fine-tune or resume YOLO11 on DocLayNet and return the run directory."""
    from ultralytics import YOLO

    disable_external_loggers()
    n_gpus = detect_gpu_count()
    device = select_train_device(n_gpus)
    batch = resolve_batch_size(cfg, n_gpus)

    project_dir = runs_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    run_dir = project_dir / cfg.custom_model_name

    print(
        f"Training on device={device} | batch={batch} | imgsz={cfg.imgsz} | epochs={cfg.epochs}",
        flush=True,
    )

    if cfg.resume_checkpoint:
        resume_src = Path(cfg.resume_checkpoint)
        if not resume_src.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_src}")
        # Copy into writable run directory so resuming from read-only inputs never fails.
        local_weights_dir = run_dir / "weights"
        local_weights_dir.mkdir(parents=True, exist_ok=True)
        local_last_pt = local_weights_dir / "last.pt"
        if resume_src.resolve() != local_last_pt.resolve():
            shutil.copy2(resume_src, local_last_pt)
        model = YOLO(str(local_last_pt))
        model.train(resume=True, device=device, workers=cfg.workers)
    else:
        model = YOLO(cfg.base_model)
        model.train(
            data=str(data_yaml.resolve()),
            epochs=cfg.epochs,
            imgsz=cfg.imgsz,
            batch=batch,
            device=device,
            workers=cfg.workers,
            project=str(project_dir),
            name=cfg.custom_model_name,
            exist_ok=True,
            lr0=cfg.lr0,
            cos_lr=cfg.cos_lr,
            patience=cfg.patience,
            save_period=cfg.save_period,
            amp=cfg.amp,
            cache=cfg.cache,
            plots=cfg.plots,
            val=cfg.val,
            seed=cfg.seed,
            **cfg.augmentations,
        )

    return run_dir


def summarize_training_csv(run_dir: Path) -> dict[str, Any] | None:
    """Return best validation epoch metrics from Ultralytics results.csv if present."""
    import pandas as pd

    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty or "metrics/mAP50-95(B)" not in df.columns:
        return None
    best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    return {
        "best_epoch": int(best_row["epoch"]),
        "mAP50-95": round(float(best_row["metrics/mAP50-95(B)"]), 4),
        "mAP50": round(float(best_row.get("metrics/mAP50(B)", 0.0)), 4),
    }
