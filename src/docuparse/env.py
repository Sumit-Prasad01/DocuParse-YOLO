"""Runtime environment setup, workspace path resolution, and GPU detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved directories for local or Kaggle execution."""

    is_kaggle: bool
    work_dir: Path
    data_dir: Path
    raw_dir: Path
    runs_dir: Path
    results_dir: Path
    bundle_dir: Path
    cat_splits_dir: Path


def resolve_paths(
    work_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    raw_dir: Path | str | None = None,
    for_eval: bool = False,
) -> RuntimePaths:
    """Resolve Kaggle vs local filesystem paths without hardcoding environment state."""
    is_kaggle = Path("/kaggle/working").exists()
    resolved_work = Path(work_dir) if work_dir else (Path("/kaggle/working") if is_kaggle else Path.cwd())

    if data_dir:
        resolved_data = Path(data_dir)
    elif is_kaggle:
        if for_eval and Path("/tmp/doclaynet/images/test").exists():
            resolved_data = Path("/tmp/doclaynet")
        elif for_eval:
            resolved_data = Path("/tmp/doclaynet_eval")
        else:
            resolved_data = Path("/tmp/doclaynet")
    else:
        resolved_data = resolved_work / "data" / "doclaynet"

    if raw_dir:
        resolved_raw = Path(raw_dir)
    elif is_kaggle:
        resolved_raw = Path("/tmp/doclaynet_eval_raw" if for_eval else "/tmp/doclaynet_raw")
    else:
        resolved_raw = resolved_work / ("raw_eval" if for_eval else "raw")

    cat_splits_dir = (
        Path("/tmp/doclaynet_cat_splits") if is_kaggle else (resolved_work / "tmp_cat_splits")
    )

    return RuntimePaths(
        is_kaggle=is_kaggle,
        work_dir=resolved_work,
        data_dir=resolved_data,
        raw_dir=resolved_raw,
        runs_dir=resolved_work / "runs",
        results_dir=resolved_work / "results",
        bundle_dir=resolved_work / "output_bundle",
        cat_splits_dir=cat_splits_dir,
    )


def disable_external_loggers() -> None:
    """Prevent interactive W&B / experiment logger prompts during training or DDP."""
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        from ultralytics import settings

        settings.update({"wandb": False, "clearml": False, "comet": False, "mlflow": False})
    except ImportError:
        pass


def detect_gpu_count() -> int:
    """Return available CUDA GPU count (0 if CUDA or torch is unavailable)."""
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except ImportError:
        return 0


def select_train_device(n_gpus: int | None = None) -> list[int] | int | str:
    """Return Ultralytics device spec: list of GPU indices for DDP, 0 for 1 GPU, or 'cpu'."""
    count = detect_gpu_count() if n_gpus is None else n_gpus
    if count >= 2:
        return list(range(count))
    if count == 1:
        return 0
    return "cpu"


def select_eval_device(n_gpus: int | None = None) -> int | str:
    """Return Ultralytics validation device spec (single GPU 0 or 'cpu')."""
    count = detect_gpu_count() if n_gpus is None else n_gpus
    return 0 if count >= 1 else "cpu"


def describe_hardware() -> dict[str, object]:
    """Collect PyTorch, CUDA, and GPU metadata for startup diagnostics."""
    info: dict[str, object] = {"gpus": []}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        info["gpu_count"] = n_gpus
        gpus = []
        for idx in range(n_gpus):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "vram_gb": round(props.total_memory / (1024**3), 2),
                }
            )
        info["gpus"] = gpus
    except ImportError:
        info["torch_version"] = None
        info["cuda_version"] = None
        info["gpu_count"] = 0
    return info
