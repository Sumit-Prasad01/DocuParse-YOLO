"""CLI for downloading and converting DocLayNet v1.2 into YOLO format."""

from __future__ import annotations

import argparse
from pathlib import Path

from docuparse.data import prepare_dataset, prepare_test_dataset, save_sample_grid
from docuparse.env import resolve_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docuparse-prepare",
        description="Download and convert DocLayNet v1.2 Parquet shards into YOLO format.",
    )
    parser.add_argument(
        "--mode",
        choices=("subset", "half", "full"),
        default="half",
        help="Dataset slice mode (default: half).",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Prepare only the held-out test split (used for standalone evaluation).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and reconvert even if data.yaml already exists.",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Working root directory.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Target YOLO dataset directory.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Temporary Parquet download directory.")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Thread pool size for saving converted images/labels.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save a sample ground-truth visualization grid under results/sample_labels.png.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_paths(
        work_dir=args.work_dir,
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        for_eval=args.test_only,
    )

    if args.test_only:
        data_yaml, cat_counts = prepare_test_dataset(
            test_mode=args.mode,
            data_dir=paths.data_dir,
            raw_dir=paths.raw_dir,
            force=args.force,
            max_workers=args.workers,
        )
        print(f"Prepared test dataset: {data_yaml}")
        for cat, cnt in cat_counts.items():
            print(f"  {cat:22s}: {cnt}")
    else:
        data_yaml, stats = prepare_dataset(
            mode=args.mode,
            data_dir=paths.data_dir,
            raw_dir=paths.raw_dir,
            force=args.force,
            max_workers=args.workers,
        )
        print(f"Prepared dataset: {data_yaml}")
        for split, cats in stats.items():
            print(f"  {split:5s}: {sum(cats.values()):6d} pages | {cats}")

    if args.visualize:
        split = "test" if args.test_only else "train"
        out = save_sample_grid(paths.data_dir, paths.results_dir / f"sample_{split}_labels.png", split=split)
        if out:
            print(f"Saved sample label grid: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
