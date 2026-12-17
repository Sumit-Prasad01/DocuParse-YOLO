"""Quantitative comparison plots and qualitative failure-page analysis."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from docuparse.config import CLASSES, EvalConfig

if TYPE_CHECKING:
    from PIL import Image
from docuparse.data.visualize import BoxRecord, draw_boxes, load_gt_boxes
from docuparse.env import detect_gpu_count, select_eval_device


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [x0, y0, x1, y1] bounding boxes."""
    ix = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    iy = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    inter = ix * iy
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def build_comparison_dataframe(eval_results: dict[str, dict[str, Any]]):
    """Build a summary + per-class comparison DataFrame (with Delta when comparing 2 models)."""
    import pandas as pd

    model_names = list(eval_results.keys())
    rows: list[dict[str, Any]] = []
    for key in ("mAP50-95", "mAP50", "mAP75", "precision", "recall", "fps"):
        rows.append({"Metric / Class": key, **{m: eval_results[m][key] for m in model_names}})
    for cls_name in CLASSES:
        rows.append(
            {
                "Metric / Class": cls_name,
                **{m: eval_results[m]["per_class_mAP50-95"][cls_name] for m in model_names},
            }
        )

    df = pd.DataFrame(rows).set_index("Metric / Class")
    if len(model_names) == 2:
        df["Delta (M1 - M2)"] = df[model_names[0]] - df[model_names[1]]
    return df


def plot_per_class_comparison(
    eval_results: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save a grouped horizontal bar chart of per-class mAP50-95 across models."""
    import matplotlib.pyplot as plt
    import numpy as np

    model_names = list(eval_results.keys())
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y = np.arange(len(CLASSES))
    bar_h = 0.8 / max(1, len(model_names))

    for idx, model_name in enumerate(model_names):
        vals = [eval_results[model_name]["per_class_mAP50-95"][c] for c in CLASSES]
        offset = (idx - (len(model_names) - 1) / 2.0) * bar_h
        bars = ax.barh(y + offset, vals, height=bar_h, label=model_name)
        for bar, val in zip(bars, vals):
            ax.text(
                val + 0.008,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                fontsize=8,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("mAP50-95")
    ax.set_title("Per-Class DocLayNet Test mAP50-95 Comparison")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _predict_boxes(model, img_path: Path, imgsz: int, conf: float, device, use_half: bool) -> list[BoxRecord]:
    pred = model.predict(
        str(img_path),
        imgsz=imgsz,
        conf=conf,
        device=device,
        half=use_half,
        verbose=False,
    )[0]
    return [
        (int(cls_id), xyxy, float(score))
        for xyxy, cls_id, score in zip(
            pred.boxes.xyxy.tolist(),
            pred.boxes.cls.tolist(),
            pred.boxes.conf.tolist(),
        )
    ]


def find_hardest_pages(
    model_path: str,
    test_imgs: list[Path],
    data_dir: Path,
    cfg: EvalConfig,
) -> list[tuple[float, int, Path]]:
    """Rank sampled test pages by lowest GT-box recall at cfg.iou_threshold."""
    from PIL import Image
    from ultralytics import YOLO

    if not test_imgs:
        return []
    n_gpus = detect_gpu_count()
    device = select_eval_device(n_gpus)
    use_half = cfg.half if cfg.half is not None else (n_gpus >= 1)

    model = YOLO(model_path)
    step = max(1, len(test_imgs) // max(1, cfg.max_probe_images))
    probe_imgs = test_imgs[::step][: cfg.max_probe_images]
    page_scores: list[tuple[float, int, Path]] = []

    for img_path in probe_imgs:
        with Image.open(img_path) as im:
            width, height = im.size
        lbl_path = data_dir / "labels" / "test" / f"{img_path.stem}.txt"
        gt = load_gt_boxes(lbl_path, width, height)
        if not gt:
            continue
        preds = _predict_boxes(model, img_path, cfg.imgsz, cfg.conf_threshold, device, use_half)
        matched = sum(
            1
            for gt_cls, gt_xyxy, _ in gt
            if any(
                pred_cls == gt_cls and box_iou(gt_xyxy, pred_xyxy) >= cfg.iou_threshold
                for pred_cls, pred_xyxy, _ in preds
            )
        )
        page_scores.append((matched / len(gt), len(gt), img_path))

    page_scores.sort(key=lambda item: item[0])
    return page_scores


def render_qualitative_comparisons(
    models: dict[str, str],
    hard_pages: list[Path],
    data_dir: Path,
    output_dir: Path,
    cfg: EvalConfig,
) -> list[Path]:
    """Render side-by-side Ground Truth vs model prediction PNGs for selected pages."""
    import matplotlib.pyplot as plt
    from PIL import Image
    from ultralytics import YOLO

    if not hard_pages:
        return []
    n_gpus = detect_gpu_count()
    device = select_eval_device(n_gpus)
    use_half = cfg.half if cfg.half is not None else (n_gpus >= 1)

    loaded = {name: YOLO(path) for name, path in models.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for img_path in hard_pages:
        with Image.open(img_path) as im:
            orig = im.convert("RGB")
        width, height = orig.size
        lbl_path = data_dir / "labels" / "test" / f"{img_path.stem}.txt"
        panels: list[tuple[str, Image.Image]] = [
            ("Ground Truth", draw_boxes(orig, load_gt_boxes(lbl_path, width, height)))
        ]
        for model_name, model in loaded.items():
            preds = _predict_boxes(
                model, img_path, cfg.imgsz, cfg.conf_threshold, device, use_half
            )
            panels.append((f"{model_name} ({len(preds)} boxes)", draw_boxes(orig, preds)))

        fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 9))
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, vis) in zip(axes, panels):
            ax.imshow(vis)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        plt.suptitle(img_path.name, fontsize=12)
        plt.tight_layout()
        out_path = output_dir / f"{img_path.stem}_comparison.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths
