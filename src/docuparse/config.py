"""Constants and structured configurations for DocuParse-YOLO."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DOCLAYNET_REPO = "docling-project/DocLayNet-v1.2"

# DocLayNet category_id 1..11 -> YOLO class 0..10
CLASSES: tuple[str, ...] = (
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
)

COLORS: dict[str, str] = {
    "Caption": "#e6194b",
    "Footnote": "#911eb4",
    "Formula": "#f58231",
    "List-item": "#3cb44b",
    "Page-footer": "#808080",
    "Page-header": "#808080",
    "Picture": "#4363d8",
    "Section-header": "#f032e6",
    "Table": "#ffe119",
    "Text": "#42d4f4",
    "Title": "#000075",
}

DEFAULT_AUGMENTATIONS: dict[str, float | int] = {
    "fliplr": 0.0,
    "flipud": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 3,
    "hsv_h": 0.0,
    "hsv_s": 0.2,
    "hsv_v": 0.3,
    "degrees": 0.0,
    "scale": 0.25,
    "translate": 0.05,
}


@dataclass
class TrainConfig:
    """Configuration for DocLayNet YOLO11 training and artifact bundling."""

    custom_model_name: str = "doclayout_y11s_v1"
    base_model: str = "yolo11s.pt"
    data_mode: str = "half"
    resume_checkpoint: str | None = None
    epochs: int = 25
    imgsz: int = 1024
    batch: int | None = None
    workers: int = 2
    lr0: float = 0.01
    patience: int = 50
    save_period: int = 5
    run_test_eval: bool = True
    export_onnx: bool = False
    archive_outputs: bool = False
    augmentations: dict[str, float | int] = field(
        default_factory=lambda: dict(DEFAULT_AUGMENTATIONS)
    )
    cos_lr: bool = True
    amp: bool = True
    cache: bool = False
    plots: bool = True
    val: bool = True
    seed: int = 0

    @classmethod
    def from_yaml(cls, path: Path | str) -> TrainConfig:
        """Load training configuration from a YAML file."""
        raw = _load_yaml_dict(path)
        augs = dict(DEFAULT_AUGMENTATIONS)
        if isinstance(raw.get("augmentations"), dict):
            augs.update(raw["augmentations"])
        raw["augmentations"] = augs
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class EvalConfig:
    """Configuration for DocLayNet test evaluation and failure analysis."""

    test_mode: str = "subset"
    imgsz: int = 1024
    batch: int | None = None
    half: bool | None = None
    include_public_baseline: bool = True
    baseline_repo_id: str = "hantian/yolo-doclaynet"
    baseline_filename: str = "yolov11s-doclaynet.pt"
    baseline_display_name: str = "yolov11s-doclaynet (baseline)"
    models: dict[str, str] = field(default_factory=dict)
    run_category_breakdown: bool = True
    run_failure_analysis: bool = True
    max_probe_images: int = 200
    num_hard_pages: int = 3
    conf_threshold: float = 0.25
    iou_threshold: float = 0.5
    archive_outputs: bool = False

    @classmethod
    def from_yaml(cls, path: Path | str) -> EvalConfig:
        """Load evaluation configuration from a YAML file."""
        raw = _load_yaml_dict(path)
        if raw.get("models") is None:
            raw["models"] = {}
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def _load_yaml_dict(path: Path | str) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data
