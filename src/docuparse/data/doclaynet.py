"""Download and convert DocLayNet v1.2 Parquet shards into YOLO detection format."""

from __future__ import annotations

import io
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from docuparse.config import CLASSES, DOCLAYNET_REPO


def build_plan(mode: str) -> dict[str, tuple[list[str], int]]:
    """Build shard and stride plan for train/val/test splits."""
    if mode == "subset":
        return {
            "train": ([f"data/train-{i:05d}-of-00072.parquet" for i in range(0, 72, 8)], 1),
            "val": ([f"data/validation-{i:05d}-of-00007.parquet" for i in (0, 3, 6)], 3),
            "test": ([f"data/test-{i:05d}-of-00006.parquet" for i in (0, 2, 4)], 1),
        }
    if mode == "half":
        return {
            "train": ([f"data/train-{i:05d}-of-00072.parquet" for i in range(0, 72, 2)], 1),
            "val": ([f"data/validation-{i:05d}-of-00007.parquet" for i in range(7)], 2),
            "test": ([f"data/test-{i:05d}-of-00006.parquet" for i in range(6)], 1),
        }
    if mode == "full":
        return {
            "train": ([f"data/train-{i:05d}-of-00072.parquet" for i in range(72)], 1),
            "val": ([f"data/validation-{i:05d}-of-00007.parquet" for i in range(7)], 1),
            "test": ([f"data/test-{i:05d}-of-00006.parquet" for i in range(6)], 1),
        }
    raise ValueError(f"Unknown data mode: {mode!r}. Expected 'subset', 'half', or 'full'.")


def build_test_plan(test_mode: str) -> dict[str, tuple[list[str], int]]:
    """Build shard and stride plan for the held-out test split only."""
    if test_mode == "subset":
        shards = [f"data/test-{i:05d}-of-00006.parquet" for i in (0, 2, 4)]
    elif test_mode in ("half", "full"):
        shards = [f"data/test-{i:05d}-of-00006.parquet" for i in range(6)]
    else:
        raise ValueError(f"Unknown test mode: {test_mode!r}. Expected 'subset' or 'full'.")
    return {"test": (shards, 1)}


def convert_bboxes_to_yolo(
    bboxes: Iterable[tuple[float, float, float, float]],
    category_ids: Iterable[int],
    width: int,
    height: int,
) -> list[str]:
    """Convert DocLayNet (x, y, w, h) boxes and 1-based category IDs to YOLO label lines."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    lines: list[str] = []
    for (x, y, w, h), cat_id in zip(bboxes, category_ids):
        if w <= 0 or h <= 0:
            continue
        cx = min(max((x + w / 2.0) / width, 0.0), 1.0)
        cy = min(max((y + h / 2.0) / height, 0.0), 1.0)
        nw = min(w / width, 1.0)
        nh = min(h / height, 1.0)
        lines.append(f"{int(cat_id) - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def _save_sample(task: tuple[bytes, Path, Path, str]) -> None:
    from PIL import Image

    img_bytes, img_path, lbl_path, label_text = task
    Image.open(io.BytesIO(img_bytes)).convert("RGB").save(img_path, quality=90)
    lbl_path.write_text(label_text, encoding="utf-8")


def convert_shard(
    split: str,
    shard: str,
    stride: int,
    data_dir: Path,
    raw_dir: Path,
    stats: dict[str, dict[str, int]],
    pool: ThreadPoolExecutor,
    repo: str = DOCLAYNET_REPO,
) -> None:
    """Download one Parquet shard, convert matching rows to YOLO files, and delete the parquet."""
    from PIL import Image
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = Path(hf_hub_download(repo, shard, repo_type="dataset", local_dir=str(raw_dir)))
    pf = pq.ParquetFile(parquet_path)
    img_dir = data_dir / "images" / split
    lbl_dir = data_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    cols = ["image", "bboxes", "category_id", "metadata"]
    row_idx = 0
    try:
        for rg in range(pf.num_row_groups):
            tasks: list[tuple[bytes, Path, Path, str]] = []
            for record in pf.read_row_group(rg, columns=cols).to_pylist():
                row_idx += 1
                if (row_idx - 1) % stride:
                    continue
                meta = record["metadata"]
                name = f"{meta['doc_category']}_{meta['page_hash'][:16]}"
                img_bytes = record["image"]["bytes"]
                with Image.open(io.BytesIO(img_bytes)) as im:
                    width, height = im.size
                lines = convert_bboxes_to_yolo(
                    record["bboxes"], record["category_id"], width, height
                )
                tasks.append(
                    (
                        img_bytes,
                        img_dir / f"{name}.jpg",
                        lbl_dir / f"{name}.txt",
                        "\n".join(lines),
                    )
                )
                split_stats = stats.setdefault(split, {})
                doc_cat = meta["doc_category"]
                split_stats[doc_cat] = split_stats.get(doc_cat, 0) + 1
            if tasks:
                list(pool.map(_save_sample, tasks))
    finally:
        # Delete parquet immediately so Kaggle /tmp and working quotas stay bounded.
        if parquet_path.exists():
            parquet_path.unlink()


def write_data_yaml(
    data_dir: Path,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
    test_rel: str = "images/test",
) -> Path:
    """Write Ultralytics data.yaml using an absolute root path for DDP reliability."""
    data_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = data_dir / "data.yaml"
    names_block = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    data_yaml.write_text(
        f"path: {data_dir.resolve()}\n"
        f"train: {train_rel}\n"
        f"val: {val_rel}\n"
        f"test: {test_rel}\n"
        f"names:\n{names_block}",
        encoding="utf-8",
    )
    return data_yaml


def _run_conversion_plan(
    plan: dict[str, tuple[list[str], int]],
    data_dir: Path,
    raw_dir: Path,
    max_workers: int = 4,
    repo: str = DOCLAYNET_REPO,
) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for split, (shards, stride) in plan.items():
            for idx, shard in enumerate(shards, 1):
                convert_shard(
                    split=split,
                    shard=shard,
                    stride=stride,
                    data_dir=data_dir,
                    raw_dir=raw_dir,
                    stats=stats,
                    pool=pool,
                    repo=repo,
                )
                total_split = sum(stats.get(split, {}).values())
                print(
                    f"[{split} {idx}/{len(shards)}] {Path(shard).name} -> {total_split} pages",
                    flush=True,
                )
    shutil.rmtree(raw_dir, ignore_errors=True)
    return stats


def prepare_dataset(
    mode: str,
    data_dir: Path,
    raw_dir: Path,
    force: bool = False,
    max_workers: int = 4,
) -> tuple[Path, dict[str, dict[str, int]]]:
    """Prepare train/val/test DocLayNet YOLO dataset, reusing existing data unless forced."""
    data_yaml = data_dir / "data.yaml"
    stats_path = data_dir / "stats.json"

    if not force and data_yaml.exists() and stats_path.exists():
        print(f"Found existing dataset at {data_dir}, skipping download.")
        return data_yaml, json.loads(stats_path.read_text(encoding="utf-8"))

    random.seed(0)
    plan = build_plan(mode)
    stats = _run_conversion_plan(plan, data_dir=data_dir, raw_dir=raw_dir, max_workers=max_workers)
    write_data_yaml(data_dir)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return data_yaml, stats


def prepare_test_dataset(
    test_mode: str,
    data_dir: Path,
    raw_dir: Path,
    force: bool = False,
    max_workers: int = 4,
) -> tuple[Path, dict[str, int]]:
    """Prepare held-out DocLayNet test split for evaluation, reusing existing files if present."""
    data_yaml = data_dir / "data.yaml"
    test_img_dir = data_dir / "images" / "test"

    if not force and test_img_dir.exists() and any(test_img_dir.glob("*.jpg")) and data_yaml.exists():
        print(f"Reusing existing test set at {data_dir}")
        return data_yaml, summarize_test_categories(data_dir)

    plan = build_test_plan(test_mode)
    _run_conversion_plan(plan, data_dir=data_dir, raw_dir=raw_dir, max_workers=max_workers)
    write_data_yaml(
        data_dir,
        train_rel="images/test",
        val_rel="images/test",
        test_rel="images/test",
    )
    return data_yaml, summarize_test_categories(data_dir)


def summarize_test_categories(data_dir: Path) -> dict[str, int]:
    """Count test page images grouped by document category encoded in filename."""
    cat_counts: dict[str, int] = {}
    test_imgs = sorted((data_dir / "images" / "test").glob("*.jpg"))
    for img_path in test_imgs:
        category = img_path.stem.rsplit("_", 1)[0]
        cat_counts[category] = cat_counts.get(category, 0) + 1
    return dict(sorted(cat_counts.items()))
