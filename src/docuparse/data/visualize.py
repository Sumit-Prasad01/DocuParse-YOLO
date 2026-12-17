"""Bounding-box loading and visual inspection utilities for DocLayNet pages."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from docuparse.config import CLASSES, COLORS

if TYPE_CHECKING:
    from PIL import Image

BoxRecord = tuple[int, list[float], float]


def load_gt_boxes(label_path: Path, width: int, height: int) -> list[BoxRecord]:
    """Load YOLO-format ground-truth boxes as (cls_id, [x0, y0, x1, y1], conf=1.0)."""
    boxes: list[BoxRecord] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls_id, cx, cy, bw, bh = map(float, line.split())
        boxes.append(
            (
                int(cls_id),
                [
                    (cx - bw / 2.0) * width,
                    (cy - bh / 2.0) * height,
                    (cx + bw / 2.0) * width,
                    (cy + bh / 2.0) * height,
                ],
                1.0,
            )
        )
    return boxes


def draw_boxes(img: Image.Image, boxes: Sequence[BoxRecord]) -> Image.Image:
    """Draw colored bounding boxes and class labels onto a copy of an image."""
    from PIL import ImageDraw

    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    for cls_id, (x0, y0, x1, y1), conf in boxes:
        name = CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id)
        color = COLORS.get(name, "#ff0000")
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = name if conf >= 0.999 else f"{name} {conf:.2f}"
        draw.text((x0 + 3, max(0.0, y0 - 12)), label, fill=color)
    return vis


def save_sample_grid(
    data_dir: Path,
    output_path: Path,
    split: str = "train",
    num_samples: int = 4,
    seed: int = 0,
) -> Path | None:
    """Render a side-by-side grid of sample pages with ground-truth boxes."""
    import matplotlib.pyplot as plt
    from PIL import Image

    imgs = sorted((data_dir / "images" / split).glob("*.jpg"))
    if not imgs:
        return None

    rng = random.Random(seed)
    sampled = rng.sample(imgs, min(num_samples, len(imgs)))

    fig, axes = plt.subplots(1, len(sampled), figsize=(5 * len(sampled), 7))
    if len(sampled) == 1:
        axes = [axes]

    for ax, img_path in zip(axes, sampled):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        lbl_path = data_dir / "labels" / split / f"{img_path.stem}.txt"
        boxes = load_gt_boxes(lbl_path, *rgb.size)
        ax.imshow(draw_boxes(rgb, boxes))
        ax.set_title(img_path.stem[:28], fontsize=9)
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
