"""Core DocLayNet test evaluation, per-category breakdown, and report writers."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from docuparse.config import CLASSES, EvalConfig
from docuparse.env import detect_gpu_count, disable_external_loggers, select_eval_device


def sanitize_model_name(name: str) -> str:
    """Sanitize a display name into a filesystem-safe directory name."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def _resolve_eval_runtime(cfg: EvalConfig) -> tuple[int | str, int, bool]:
    n_gpus = detect_gpu_count()
    device = select_eval_device(n_gpus)
    batch = cfg.batch if cfg.batch is not None else (16 if n_gpus >= 1 else 8)
    use_half = cfg.half if cfg.half is not None else (n_gpus >= 1)
    return device, batch, use_half


def _clear_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def evaluate_models(
    models: dict[str, str],
    data_yaml: Path,
    runs_dir: Path,
    cfg: EvalConfig,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Run Ultralytics val(split='test') across all queued models."""
    from ultralytics import YOLO

    disable_external_loggers()
    device, batch, use_half = _resolve_eval_runtime(cfg)
    eval_results: dict[str, dict[str, Any]] = {}
    eval_dirs: dict[str, Path] = {}

    for name, weights_path in models.items():
        print(f"Evaluating: {name} ...", flush=True)
        t0 = time.perf_counter()
        model = YOLO(weights_path)
        result = model.val(
            data=str(data_yaml.resolve()),
            split="test",
            imgsz=cfg.imgsz,
            batch=batch,
            device=device,
            half=use_half,
            plots=True,
            verbose=False,
            project=str(runs_dir.resolve() / "eval"),
            name=sanitize_model_name(name),
            exist_ok=True,
        )
        elapsed = time.perf_counter() - t0
        per_class = {
            CLASSES[c]: round(float(result.box.maps[c]), 4) for c in range(len(CLASSES))
        }
        speed_ms = {k: round(float(v), 2) for k, v in (result.speed or {}).items()}
        total_ms = sum(speed_ms.values()) if speed_ms else 0.0

        eval_results[name] = {
            "weights": weights_path,
            "mAP50-95": round(float(result.box.map), 4),
            "mAP50": round(float(result.box.map50), 4),
            "mAP75": round(float(getattr(result.box, "map75", 0.0)), 4),
            "precision": round(float(result.box.mp), 4),
            "recall": round(float(result.box.mr), 4),
            "speed_ms_per_img": speed_ms,
            "fps": round(1000.0 / total_ms, 1) if total_ms > 0 else None,
            "wall_time_s": round(elapsed, 1),
            "per_class_mAP50-95": per_class,
        }
        eval_dirs[name] = Path(result.save_dir)
        print(
            f"  -> mAP50-95={eval_results[name]['mAP50-95']:.4f} | "
            f"mAP50={eval_results[name]['mAP50']:.4f} | "
            f"FPS={eval_results[name]['fps']} | time={elapsed:.1f}s",
            flush=True,
        )

        del model
        _clear_memory()

    return eval_results, eval_dirs


def write_eval_reports(
    eval_results: dict[str, dict[str, Any]],
    results_dir: Path,
) -> tuple[Path, Path]:
    """Write eval.json and eval.md comparison tables to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "eval.json"
    md_path = results_dir / "eval.md"

    json_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    model_names = list(eval_results.keys())
    md_lines = [
        "| Class | " + " | ".join(model_names) + " |",
        "|---|" + "---|" * len(model_names),
        "| **mAP50-95 (all)** | "
        + " | ".join(f"**{eval_results[n]['mAP50-95']:.3f}**" for n in model_names)
        + " |",
        "| mAP50 (all) | "
        + " | ".join(f"{eval_results[n]['mAP50']:.3f}" for n in model_names)
        + " |",
        "| mAP75 (all) | "
        + " | ".join(f"{eval_results[n]['mAP75']:.3f}" for n in model_names)
        + " |",
        "| Precision | "
        + " | ".join(f"{eval_results[n]['precision']:.3f}" for n in model_names)
        + " |",
        "| Recall | "
        + " | ".join(f"{eval_results[n]['recall']:.3f}" for n in model_names)
        + " |",
    ]
    for cls_name in CLASSES:
        md_lines.append(
            f"| {cls_name} | "
            + " | ".join(
                f"{eval_results[n]['per_class_mAP50-95'][cls_name]:.3f}"
                for n in model_names
            )
            + " |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path


def evaluate_by_category(
    models: dict[str, str],
    data_dir: Path,
    cat_splits_dir: Path,
    results_dir: Path,
    cfg: EvalConfig,
) -> Path:
    """Evaluate each model separately per DocLayNet document category and save CSV."""
    import pandas as pd
    from ultralytics import YOLO

    disable_external_loggers()
    device, batch, use_half = _resolve_eval_runtime(cfg)
    cat_splits_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    test_imgs = sorted((data_dir / "images" / "test").glob("*.jpg"))
    cat_imgs: dict[str, list[str]] = {}
    for img_path in test_imgs:
        category = img_path.stem.rsplit("_", 1)[0]
        cat_imgs.setdefault(category, []).append(str(img_path.resolve()))

    names_block = "".join(f"  {i}: {cls_name}\n" for i, cls_name in enumerate(CLASSES))
    cat_rows: list[dict[str, Any]] = []

    for name, weights_path in models.items():
        model = YOLO(weights_path)
        for category, paths in sorted(cat_imgs.items()):
            txt_path = cat_splits_dir / f"{category}.txt"
            txt_path.write_text("\n".join(paths), encoding="utf-8")
            yaml_path = cat_splits_dir / f"{category}.yaml"
            yaml_path.write_text(
                f"path: {data_dir.resolve()}\n"
                f"train: {txt_path.resolve()}\n"
                f"val: {txt_path.resolve()}\n"
                f"test: {txt_path.resolve()}\n"
                f"names:\n{names_block}",
                encoding="utf-8",
            )
            result = model.val(
                data=str(yaml_path.resolve()),
                split="test",
                imgsz=cfg.imgsz,
                batch=batch,
                device=device,
                half=use_half,
                plots=False,
                verbose=False,
            )
            cat_rows.append(
                {
                    "Model": name,
                    "Category": category,
                    "Pages": len(paths),
                    "mAP50-95": round(float(result.box.map), 4),
                    "mAP50": round(float(result.box.map50), 4),
                }
            )
        del model
        _clear_memory()

    csv_path = results_dir / "per_category_eval.csv"
    pd.DataFrame(cat_rows).to_csv(csv_path, index=False)
    return csv_path
