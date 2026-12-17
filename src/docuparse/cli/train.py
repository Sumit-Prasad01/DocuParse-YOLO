"""CLI for preparing data, fine-tuning YOLO11 on DocLayNet, and bundling outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from docuparse.config import TrainConfig
from docuparse.data import prepare_dataset, save_sample_grid
from docuparse.env import describe_hardware, disable_external_loggers, resolve_paths
from docuparse.training import (
    archive_directory,
    bundle_outputs,
    run_quick_test_eval,
    summarize_training_csv,
    train_model,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docuparse-train",
        description="Fine-tune YOLO11 on DocLayNet v1.2 with document-aware augmentations.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to train YAML config.")
    parser.add_argument("--name", type=str, default=None, help="Override custom_model_name.")
    parser.add_argument("--base-model", type=str, default=None, help="Override base_model (.pt or .yaml).")
    parser.add_argument(
        "--data-mode",
        choices=("subset", "half", "full"),
        default=None,
        help="Override dataset slice mode.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to last.pt to resume training.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch", type=int, default=None, help="Override global batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size.")
    parser.add_argument("--skip-test-eval", action="store_true", help="Skip post-training test evaluation.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best.pt to ONNX in output_bundle.")
    parser.add_argument("--archive", action="store_true", help="Zip output_bundle to work_dir/output_bundle.zip.")
    parser.add_argument("--visualize-samples", action="store_true", help="Save GT sample grid before training.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Working root directory.")
    parser.add_argument("--data-dir", type=Path, default=None, help="YOLO dataset directory.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Temporary Parquet download directory.")
    return parser


def _apply_overrides(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    if args.name is not None:
        cfg.custom_model_name = args.name
    if args.base_model is not None:
        cfg.base_model = args.base_model
    if args.data_mode is not None:
        cfg.data_mode = args.data_mode
    if args.resume is not None:
        cfg.resume_checkpoint = args.resume
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch is not None:
        cfg.batch = args.batch
    if args.imgsz is not None:
        cfg.imgsz = args.imgsz
    if args.skip_test_eval:
        cfg.run_test_eval = False
    if args.export_onnx:
        cfg.export_onnx = True
    if args.archive:
        cfg.archive_outputs = True
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    disable_external_loggers()

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    cfg = _apply_overrides(cfg, args)
    paths = resolve_paths(work_dir=args.work_dir, data_dir=args.data_dir, raw_dir=args.raw_dir)

    hw = describe_hardware()
    print(
        f"Environment: {'Kaggle' if paths.is_kaggle else 'Local'} | "
        f"PyTorch: {hw['torch_version']} | GPUs: {hw['gpu_count']}",
        flush=True,
    )

    data_yaml, stats = prepare_dataset(
        mode=cfg.data_mode,
        data_dir=paths.data_dir,
        raw_dir=paths.raw_dir,
    )
    for split, cats in stats.items():
        print(f"  {split:5s}: {sum(cats.values()):6d} pages", flush=True)

    if args.visualize_samples:
        save_sample_grid(paths.data_dir, paths.results_dir / "sample_train_labels.png", split="train")

    run_dir = train_model(cfg=cfg, data_yaml=data_yaml, runs_dir=paths.runs_dir)
    best_pt = run_dir / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best_pt} (exists={best_pt.exists()})")

    val_summary = summarize_training_csv(run_dir)
    if val_summary:
        print(
            f"Best val epoch {val_summary['best_epoch']}: "
            f"mAP50-95={val_summary['mAP50-95']:.4f}, mAP50={val_summary['mAP50']:.4f}"
        )

    test_summary = None
    if cfg.run_test_eval and best_pt.exists():
        test_summary = run_quick_test_eval(
            best_pt=best_pt,
            data_yaml=data_yaml,
            runs_dir=paths.runs_dir,
            cfg=cfg,
        )
        print(f"Test mAP50-95: {test_summary['mAP50-95']:.4f} | mAP50: {test_summary['mAP50']:.4f}")

    saved = bundle_outputs(
        run_dir=run_dir,
        stats_path=paths.data_dir / "stats.json",
        bundle_dir=paths.bundle_dir,
        work_dir=paths.work_dir,
        cfg=cfg,
        test_summary=test_summary,
    )
    print(f"Bundled {len(saved)} artifact(s) into {paths.bundle_dir}")

    if cfg.archive_outputs:
        zip_path = archive_directory(paths.bundle_dir, paths.work_dir / "output_bundle")
        print(f"Archived bundle: {zip_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
