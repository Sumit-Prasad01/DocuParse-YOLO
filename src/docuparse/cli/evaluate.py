"""CLI for evaluating fine-tuned and baseline DocLayNet YOLO11 checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from docuparse.config import EvalConfig
from docuparse.data import prepare_test_dataset
from docuparse.env import describe_hardware, disable_external_loggers, resolve_paths
from docuparse.evaluation import (
    build_comparison_dataframe,
    evaluate_by_category,
    evaluate_models,
    find_hardest_pages,
    plot_per_class_comparison,
    render_qualitative_comparisons,
    resolve_models,
    write_eval_reports,
)
from docuparse.training.bundler import archive_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docuparse-eval",
        description="Evaluate DocLayNet checkpoints with per-class, per-category, and failure analysis.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to eval YAML config.")
    parser.add_argument(
        "--test-mode",
        choices=("subset", "full"),
        default=None,
        help="Evaluate on 3-shard subset or all 6 test shards.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Explicit model entry (repeatable), e.g. --model doclayout_y11s_v1=path/to/best.pt",
    )
    parser.add_argument(
        "--search-dir",
        action="append",
        type=Path,
        default=[],
        help="Extra directory to scan for trained .pt checkpoints (repeatable).",
    )
    parser.add_argument("--no-baseline", action="store_true", help="Skip Hugging Face baseline model.")
    parser.add_argument("--skip-categories", action="store_true", help="Skip per-document-category breakdown.")
    parser.add_argument("--skip-failures", action="store_true", help="Skip hardest-page failure rendering.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size.")
    parser.add_argument("--batch", type=int, default=None, help="Override evaluation batch size.")
    parser.add_argument("--archive", action="store_true", help="Zip work_dir outputs to work_dir/all_outputs.zip.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Working root directory.")
    parser.add_argument("--data-dir", type=Path, default=None, help="YOLO dataset directory.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Temporary Parquet download directory.")
    return parser


def _parse_model_flags(entries: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Invalid --model specification {entry!r}; expected NAME=PATH.")
        name, path = entry.split("=", 1)
        parsed[name.strip()] = path.strip()
    return parsed


def _apply_overrides(cfg: EvalConfig, args: argparse.Namespace) -> EvalConfig:
    if args.test_mode is not None:
        cfg.test_mode = args.test_mode
    if args.model:
        cfg.models.update(_parse_model_flags(args.model))
    if args.no_baseline:
        cfg.include_public_baseline = False
    if args.skip_categories:
        cfg.run_category_breakdown = False
    if args.skip_failures:
        cfg.run_failure_analysis = False
    if args.imgsz is not None:
        cfg.imgsz = args.imgsz
    if args.batch is not None:
        cfg.batch = args.batch
    if args.archive:
        cfg.archive_outputs = True
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    disable_external_loggers()

    cfg = EvalConfig.from_yaml(args.config) if args.config else EvalConfig()
    cfg = _apply_overrides(cfg, args)
    paths = resolve_paths(
        work_dir=args.work_dir,
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        for_eval=True,
    )

    hw = describe_hardware()
    print(
        f"Environment: {'Kaggle' if paths.is_kaggle else 'Local'} | GPUs: {hw['gpu_count']}",
        flush=True,
    )

    default_roots = [Path("/kaggle/input"), paths.work_dir] if paths.is_kaggle else [paths.work_dir]
    search_roots = list(args.search_dir) + default_roots
    models = resolve_models(cfg, search_roots=search_roots)
    print("Models queued for evaluation:")
    for name, weights in models.items():
        print(f"  {name:32s} -> {weights}")

    data_yaml, cat_counts = prepare_test_dataset(
        test_mode=cfg.test_mode,
        data_dir=paths.data_dir,
        raw_dir=paths.raw_dir,
    )
    print(f"Total test pages: {sum(cat_counts.values())} | Categories: {cat_counts}")

    eval_results, _ = evaluate_models(
        models=models,
        data_yaml=data_yaml,
        runs_dir=paths.runs_dir,
        cfg=cfg,
    )
    json_path, md_path = write_eval_reports(eval_results, paths.results_dir)
    plot_path = plot_per_class_comparison(eval_results, paths.results_dir / "per_class_comparison.png")
    comp_df = build_comparison_dataframe(eval_results)
    print(comp_df.round(4).to_string())
    print(f"Saved: {json_path}, {md_path}, {plot_path}")

    if cfg.run_category_breakdown:
        cat_csv = evaluate_by_category(
            models=models,
            data_dir=paths.data_dir,
            cat_splits_dir=paths.cat_splits_dir,
            results_dir=paths.results_dir,
            cfg=cfg,
        )
        print(f"Saved per-category breakdown: {cat_csv}")

    if cfg.run_failure_analysis:
        test_imgs = sorted((paths.data_dir / "images" / "test").glob("*.jpg"))
        primary_name = next(iter(models))
        scored = find_hardest_pages(
            model_path=models[primary_name],
            test_imgs=test_imgs,
            data_dir=paths.data_dir,
            cfg=cfg,
        )
        hard_pages = [item[2] for item in scored[: cfg.num_hard_pages]]
        rendered = render_qualitative_comparisons(
            models=models,
            hard_pages=hard_pages,
            data_dir=paths.data_dir,
            output_dir=paths.results_dir / "failure_cases",
            cfg=cfg,
        )
        print(f"Rendered {len(rendered)} failure-case comparison figure(s).")

    if cfg.archive_outputs:
        zip_path = archive_directory(paths.results_dir, paths.work_dir / "eval_results")
        print(f"Archived results: {zip_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
