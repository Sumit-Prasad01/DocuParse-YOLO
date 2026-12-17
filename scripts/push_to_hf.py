"""Package and push DocuParse-YOLO weights, ONNX exports, and evals to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docuparse.config import CLASSES, DOCLAYNET_REPO  # noqa: E402


def _load_eval_metrics(evals_dir: Path | None) -> tuple[dict | None, dict | None]:
    if not evals_dir or not evals_dir.exists():
        return None, None
    eval_json = evals_dir / "eval" / "eval.json"
    test_eval_json = evals_dir / "train" / "test_eval.json"
    eval_data = json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.exists() else None
    test_data = (
        json.loads(test_eval_json.read_text(encoding="utf-8"))
        if test_eval_json.exists()
        else None
    )
    return eval_data, test_data


def build_model_card(
    repo_id: str,
    weights_name: str,
    onnx_names: Sequence[str] = (),
    evals_dir: Path | None = None,
    license_id: str = "mit",
) -> str:
    """Generate a Hugging Face Model Card (README.md) with YAML metadata and metrics."""
    eval_data, test_data = _load_eval_metrics(evals_dir)

    metrics_block = ""
    if eval_data:
        primary_name = next(iter(eval_data))
        primary = eval_data[primary_name]
        metrics_block = (
            "## Evaluation Results (DocLayNet v1.2 Test Subset, 2,500 Pages, `imgsz=1024`)\n\n"
            f"| Metric | `{primary_name}` |\n"
            "|---|---:|\n"
            f"| mAP50-95 | {primary.get('mAP50-95', 'N/A')} |\n"
            f"| mAP50 | {primary.get('mAP50', 'N/A')} |\n"
            f"| mAP75 | {primary.get('mAP75', 'N/A')} |\n"
            f"| Precision | {primary.get('precision', 'N/A')} |\n"
            f"| Recall | {primary.get('recall', 'N/A')} |\n"
            f"| Throughput (FPS on T4) | {primary.get('fps', 'N/A')} |\n\n"
        )
    elif test_data:
        metrics_block = (
            "## Evaluation Results (DocLayNet v1.2 Test Split)\n\n"
            f"- **mAP50-95**: {test_data.get('mAP50-95', 'N/A')}\n"
            f"- **mAP50**: {test_data.get('mAP50', 'N/A')}\n"
            f"- **Precision**: {test_data.get('precision', 'N/A')}\n"
            f"- **Recall**: {test_data.get('recall', 'N/A')}\n\n"
        )

    classes_list = "\n".join(f"- `{idx}`: `{name}`" for idx, name in enumerate(CLASSES))
    files_lines = [f"- `{weights_name}` — PyTorch Ultralytics YOLO11 checkpoint"]
    for name in onnx_names:
        files_lines.append(f"- `{name}` — Exported ONNX model")
    files_block = "\n".join(files_lines)

    return (
        "---\n"
        "library_name: ultralytics\n"
        f"license: {license_id}\n"
        "tags:\n"
        "- yolo11\n"
        "- object-detection\n"
        "- document-layout-analysis\n"
        "- doclaynet\n"
        "- onnx\n"
        "datasets:\n"
        f"- {DOCLAYNET_REPO}\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "YOLO11s document layout detector fine-tuned on **DocLayNet v1.2** (11 layout classes) "
        "with document-orientation-safe augmentations (`fliplr=0.0`, `flipud=0.0`, `degrees=0.0`).\n\n"
        "## Included Model Files\n\n"
        f"{files_block}\n\n"
        f"{metrics_block}"
        "## Layout Classes\n\n"
        f"{classes_list}\n\n"
        "## Quick Inference (Ultralytics)\n\n"
        "```python\n"
        "from huggingface_hub import hf_hub_download\n"
        "from ultralytics import YOLO\n\n"
        f'weights = hf_hub_download(repo_id="{repo_id}", filename="{weights_name}")\n'
        "model = YOLO(weights)\n"
        'results = model.predict("page.jpg", imgsz=1024, conf=0.25)\n'
        "results[0].show()\n"
        "```\n"
    )


def _copy_filtered_evals(evals_dir: Path, dst_evals: Path, evals_mode: str) -> None:
    """Copy either summary-only, summary+SVG curves, or full evals into dst_evals."""
    if evals_mode == "full":
        shutil.copytree(evals_dir, dst_evals, dirs_exist_ok=True)
        return

    summary_rel_paths = (
        Path("README.md"),
        Path("train/args.yaml"),
        Path("train/results.csv"),
        Path("train/stats.json"),
        Path("train/test_eval.json"),
        Path("eval/eval.json"),
        Path("eval/eval.md"),
        Path("eval/per_category_eval.csv"),
        Path("eval/per_class_comparison.png"),
    )
    for rel in summary_rel_paths:
        src = evals_dir / rel
        if src.exists():
            dst = dst_evals / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if evals_mode == "curves":
        plots_root = evals_dir / "eval" / "plots"
        if plots_root.exists():
            for svg in plots_root.rglob("*.svg"):
                rel = svg.relative_to(evals_dir)
                dst = dst_evals / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(svg, dst)


def stage_upload_directory(
    staging_dir: Path,
    repo_id: str,
    weights_path: Path,
    onnx_paths: Sequence[Path] = (),
    evals_dir: Path | None = None,
    evals_mode: str = "summary",
    license_id: str = "mit",
) -> Path:
    """Copy model files, optional eval artifacts, and Model Card into staging_dir."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    if evals_mode not in ("summary", "curves", "full"):
        raise ValueError(f"Invalid evals_mode: {evals_mode!r}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_path, staging_dir / weights_path.name)

    onnx_names: list[str] = []
    for onnx_path in onnx_paths:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
        shutil.copy2(onnx_path, staging_dir / onnx_path.name)
        onnx_names.append(onnx_path.name)

    if evals_dir and evals_dir.exists():
        _copy_filtered_evals(evals_dir, staging_dir / "evals", evals_mode=evals_mode)

    card = build_model_card(
        repo_id=repo_id,
        weights_name=weights_path.name,
        onnx_names=onnx_names,
        evals_dir=evals_dir,
        license_id=license_id,
    )
    (staging_dir / "README.md").write_text(card, encoding="utf-8")
    return staging_dir


def _read_dotenv_token(env_path: Path) -> str | None:
    """Read HF_TOKEN or HUGGINGFACE_HUB_TOKEN from a .env file without mutating env."""
    if not env_path.exists():
        return None
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN") and val:
            values[key] = val
    return values.get("HF_TOKEN") or values.get("HUGGINGFACE_HUB_TOKEN")


def resolve_hf_token(cli_token: str | None, env_file: Path | None = None) -> str | None:
    """Resolve Hugging Face auth token from CLI arg, environment variables, or .env."""
    if cli_token:
        return cli_token
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_tok:
        return env_tok
    candidates = [env_file] if env_file is not None else [Path.cwd() / ".env", ROOT / ".env"]
    for candidate in candidates:
        if candidate is not None:
            tok = _read_dotenv_token(candidate)
            if tok:
                return tok
    return None


def push_to_hub(
    staging_dir: Path,
    repo_id: str,
    token: str | None = None,
    private: bool = False,
    commit_message: str = "Upload DocuParse-YOLO11s model and evaluation artifacts",
) -> str:
    """Create (if needed) and upload staging_dir contents to a Hugging Face model repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Push DocuParse-YOLO weights, optional ONNX models, and evals to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face model repo ID, e.g. 'username/docuparse-yolo11s-doclaynet'.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "artifacts/train/output_bundel/doclayout_y11s_v1.pt",
        help="Path to trained .pt checkpoint.",
    )
    parser.add_argument(
        "--onnx",
        action="append",
        type=Path,
        default=[],
        help="Optional ONNX model path to upload alongside .pt weights (repeatable).",
    )
    parser.add_argument(
        "--evals-dir",
        type=Path,
        default=ROOT / "evals",
        help="Evaluation results directory to include (omit or pass non-existent to skip).",
    )
    parser.add_argument(
        "--evals-mode",
        choices=("summary", "curves", "full"),
        default="summary",
        help="Which evals/ files to upload: 'summary' (metrics + comparison PNG), 'curves' (+ SVGs), or 'full' (+ batch JPGs).",
    )
    parser.add_argument(
        "--no-evals",
        action="store_true",
        help="Do not include the evals/ directory in the Hub upload.",
    )
    parser.add_argument("--license", default="mit", help="Model Card license identifier.")
    parser.add_argument("--private", action="store_true", help="Create a private Hugging Face repo.")
    parser.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN / cached login).")
    parser.add_argument(
        "--commit-message",
        default="Upload DocuParse-YOLO11s DocLayNet model and evaluation artifacts",
        help="Hugging Face commit message.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Optional staging directory (defaults to a temporary directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage files and generate README.md locally without uploading to Hugging Face Hub.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evals_dir = None if args.no_evals else args.evals_dir

    if args.staging_dir is not None:
        stage_upload_directory(
            staging_dir=args.staging_dir,
            repo_id=args.repo_id,
            weights_path=args.weights,
            onnx_paths=args.onnx,
            evals_dir=evals_dir,
            evals_mode=args.evals_mode,
            license_id=args.license,
        )
        staged = args.staging_dir
    elif args.dry_run:
        staged = ROOT / "artifacts" / "hf_staging"
        if staged.exists():
            shutil.rmtree(staged)
        stage_upload_directory(
            staging_dir=staged,
            repo_id=args.repo_id,
            weights_path=args.weights,
            onnx_paths=args.onnx,
            evals_dir=evals_dir,
            evals_mode=args.evals_mode,
            license_id=args.license,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            staged = stage_upload_directory(
                staging_dir=Path(tmp),
                repo_id=args.repo_id,
                weights_path=args.weights,
                onnx_paths=args.onnx,
                evals_dir=evals_dir,
                evals_mode=args.evals_mode,
                license_id=args.license,
            )
            url = push_to_hub(
                staging_dir=staged,
                repo_id=args.repo_id,
                token=resolve_hf_token(args.token),
                private=args.private,
                commit_message=args.commit_message,
            )
            print(f"Uploaded model to {url}")
        return 0

    if args.dry_run:
        print(f"Dry run complete. Staged files in: {staged}")
        for p in sorted(staged.rglob("*")):
            if p.is_file():
                print(f"  {p.relative_to(staged).as_posix()}")
        return 0

    url = push_to_hub(
        staging_dir=staged,
        repo_id=args.repo_id,
        token=resolve_hf_token(args.token),
        private=args.private,
        commit_message=args.commit_message,
    )
    print(f"Uploaded model to {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
