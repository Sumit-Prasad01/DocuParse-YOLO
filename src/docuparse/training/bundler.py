"""Post-training test check, output bundling, and archive helpers."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any

from docuparse.config import CLASSES, TrainConfig
from docuparse.env import detect_gpu_count, select_eval_device


def run_quick_test_eval(
    best_pt: Path,
    data_yaml: Path,
    runs_dir: Path,
    cfg: TrainConfig,
) -> dict[str, Any]:
    """Run single-GPU test validation right after training and return summary metrics."""
    import torch
    from ultralytics import YOLO

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_gpus = detect_gpu_count()
    device = select_eval_device(n_gpus)
    eval_model = YOLO(str(best_pt))
    result = eval_model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=cfg.imgsz,
        batch=16 if n_gpus >= 1 else 8,
        device=device,
        half=n_gpus >= 1,
        plots=True,
        verbose=False,
        project=str(runs_dir.resolve() / "eval_after_train"),
        name=cfg.custom_model_name,
        exist_ok=True,
    )
    per_class = {
        CLASSES[c]: round(float(result.box.maps[c]), 4) for c in range(len(CLASSES))
    }
    return {
        "model_name": cfg.custom_model_name,
        "weights": str(best_pt),
        "mAP50-95": round(float(result.box.map), 4),
        "mAP50": round(float(result.box.map50), 4),
        "precision": round(float(result.box.mp), 4),
        "recall": round(float(result.box.mr), 4),
        "per_class_mAP50-95": per_class,
    }


def bundle_outputs(
    run_dir: Path,
    stats_path: Path,
    bundle_dir: Path,
    work_dir: Path,
    cfg: TrainConfig,
    test_summary: dict[str, Any] | None = None,
) -> list[Path]:
    """Package trained checkpoints, logs, stats, and optional ONNX export into output_bundle."""
    from ultralytics import YOLO

    bundle_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    weights_dir = run_dir / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    custom_pt_name = f"{cfg.custom_model_name}.pt"

    for src in (last_pt, run_dir / "results.csv", run_dir / "args.yaml", stats_path):
        if src.exists():
            dst = bundle_dir / src.name
            shutil.copy2(src, dst)
            saved.append(dst)

    if best_pt.exists():
        dst_bundle = bundle_dir / custom_pt_name
        dst_work = work_dir / custom_pt_name
        shutil.copy2(best_pt, dst_bundle)
        if dst_work.resolve() != dst_bundle.resolve():
            shutil.copy2(best_pt, dst_work)
        saved.append(dst_bundle)

    if test_summary:
        eval_json = bundle_dir / "test_eval.json"
        eval_json.write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
        saved.append(eval_json)

    if cfg.export_onnx and best_pt.exists():
        onnx_path = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=cfg.imgsz, simplify=True))
        dst_onnx = bundle_dir / f"{cfg.custom_model_name}.onnx"
        shutil.copy2(onnx_path, dst_onnx)
        saved.append(dst_onnx)

    return saved


def archive_directory(source_dir: Path, archive_base: Path) -> Path:
    """Create a .zip archive from source_dir (matching Notebook 2's archive step)."""
    archive_base.parent.mkdir(parents=True, exist_ok=True)
    return Path(shutil.make_archive(str(archive_base), "zip", str(source_dir)))
