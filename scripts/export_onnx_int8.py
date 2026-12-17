"""Export a trained YOLO11 DocLayNet checkpoint (.pt) to INT8-quantized ONNX."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docuparse.env import disable_external_loggers  # noqa: E402

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


def preprocess_image_nchw(img_path: Path, imgsz: int) -> "np.ndarray":
    """Resize with YOLO letterbox padding to (1, 3, imgsz, imgsz) float32 in [0, 1]."""
    import numpy as np
    from PIL import Image

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = min(imgsz / orig_w, imgsz / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
        pad_x = (imgsz - new_w) // 2
        pad_y = (imgsz - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def collect_calibration_images(calib_dir: Path, max_images: int = 100) -> list[Path]:
    """Collect up to max_images evenly sampled image files from calib_dir."""
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")
    all_imgs = sorted(
        p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_imgs:
        raise FileNotFoundError(f"No calibration images found under {calib_dir}")
    if len(all_imgs) <= max_images:
        return all_imgs
    step = max(1, len(all_imgs) // max_images)
    return all_imgs[::step][:max_images]


def build_calibration_reader(input_name: str, image_paths: Iterable[Path], imgsz: int):
    """Create an ONNX Runtime CalibrationDataReader over document images."""
    from onnxruntime.quantization import CalibrationDataReader

    paths = list(image_paths)

    class _DocLayNetCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._iter = iter(paths)

        def get_next(self) -> dict[str, object] | None:
            try:
                img_path = next(self._iter)
            except StopIteration:
                return None
            return {input_name: preprocess_image_nchw(img_path, imgsz=imgsz)}

        def rewind(self) -> None:
            self._iter = iter(paths)

    return _DocLayNetCalibrationReader()


def export_fp32_onnx(
    weights_path: Path,
    fp32_out: Path,
    imgsz: int = 1024,
    opset: int = 17,
    simplify: bool = True,
    dynamic_axes: bool = False,
) -> Path:
    """Export YOLO11 .pt weights to FP32 ONNX using Ultralytics."""
    from ultralytics import YOLO

    disable_external_loggers()
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    fp32_out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=dynamic_axes,
        )
    )
    if exported.resolve() != fp32_out.resolve():
        shutil.move(str(exported), str(fp32_out))
    return fp32_out


def _get_onnx_input_name(onnx_path: Path) -> str:
    import onnx

    model = onnx.load(str(onnx_path))
    return model.graph.input[0].name


def quantize_onnx_int8(
    fp32_onnx: Path,
    int8_onnx: Path,
    quant_mode: str = "dynamic",
    calib_dir: Path | None = None,
    imgsz: int = 1024,
    max_calib_images: int = 100,
    per_channel: bool = True,
) -> Path:
    """Quantize an FP32 ONNX model to INT8 using static QDQ or dynamic quantization."""
    from onnxruntime.quantization import (
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    prepped_path = fp32_onnx.with_name(f"{fp32_onnx.stem}_prepped.onnx")
    model_to_quantize = fp32_onnx
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(fp32_onnx), str(prepped_path), skip_symbolic_shape=False)
        if prepped_path.exists():
            model_to_quantize = prepped_path
    except Exception as exc:  # pragma: no cover - optional pre-pass fallback
        print(f"[Info] quant_pre_process skipped ({exc}); quantizing raw FP32 ONNX.")

    int8_onnx.parent.mkdir(parents=True, exist_ok=True)

    try:
        if quant_mode == "static":
            if calib_dir is None:
                raise ValueError("--calib-dir is required for static INT8 quantization.")
            calib_imgs = collect_calibration_images(calib_dir, max_images=max_calib_images)
            input_name = _get_onnx_input_name(model_to_quantize)
            reader = build_calibration_reader(input_name, calib_imgs, imgsz=imgsz)
            print(f"Running static INT8 (QDQ) calibration on {len(calib_imgs)} image(s)...")
            quantize_static(
                model_input=str(model_to_quantize),
                model_output=str(int8_onnx),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
            )
        elif quant_mode == "dynamic":
            print("Running dynamic INT8 quantization (no calibration dataset required)...")
            quantize_dynamic(
                model_input=str(model_to_quantize),
                model_output=str(int8_onnx),
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
            )
        else:
            raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")
    finally:
        if prepped_path.exists():
            prepped_path.unlink()

    return int8_onnx


def verify_onnx_model(fp32_onnx: Path, int8_onnx: Path, imgsz: int = 1024) -> dict[str, object]:
    """Run dummy ONNX Runtime inference on FP32 and INT8 models and compare outputs."""
    import numpy as np
    import onnxruntime as ort

    dummy = np.random.default_rng(0).random((1, 3, imgsz, imgsz), dtype=np.float32)

    def _run_once(path: Path) -> tuple[np.ndarray, float]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        t0 = time.perf_counter()
        out = sess.run(None, {inp_name: dummy})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        return out, ms

    fp32_out, fp32_ms = _run_once(fp32_onnx)
    int8_out, int8_ms = _run_once(int8_onnx)
    mae = float(np.mean(np.abs(fp32_out - int8_out)))

    return {
        "fp32_shape": tuple(fp32_out.shape),
        "int8_shape": tuple(int8_out.shape),
        "fp32_cpu_ms": round(fp32_ms, 2),
        "int8_cpu_ms": round(int8_ms, 2),
        "mean_abs_diff": round(mae, 6),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a trained YOLO11 .pt checkpoint to INT8-quantized ONNX."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "artifacts/train/output_bundel/doclayout_y11s_v1.pt",
        help="Path to input YOLO11 .pt checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/export",
        help="Directory to write exported ONNX model(s).",
    )
    parser.add_argument("--imgsz", type=int, default=1024, help="Export input resolution.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--dynamic-axes", action="store_true", help="Enable dynamic batch/HW axes.")
    parser.add_argument("--no-simplify", action="store_true", help="Skip ONNX graph simplification.")
    parser.add_argument(
        "--quant-mode",
        choices=("auto", "static", "dynamic"),
        default="auto",
        help="INT8 quantization mode ('auto' picks 'static' when --calib-dir is given, else 'dynamic').",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory of document images for static INT8 calibration.",
    )
    parser.add_argument(
        "--max-calib-images",
        type=int,
        default=100,
        help="Maximum calibration images to sample when using static quantization.",
    )
    parser.add_argument(
        "--per-tensor",
        action="store_true",
        help="Use per-tensor weights instead of per-channel quantization.",
    )
    parser.add_argument(
        "--keep-fp32",
        action="store_true",
        help="Keep intermediate FP32 ONNX alongside the INT8 ONNX file.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run ONNX Runtime CPU sanity check comparing FP32 vs INT8 output shapes and latency.",
    )
    return parser


def resolve_quant_mode(quant_mode: str, calib_dir: Path | None) -> str:
    """Resolve 'auto' quantization mode based on whether a calibration directory is provided."""
    if quant_mode == "auto":
        return "static" if calib_dir is not None else "dynamic"
    return quant_mode


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = resolve_quant_mode(args.quant_mode, args.calib_dir)

    stem = args.weights.stem
    fp32_path = args.output_dir / f"{stem}.onnx"
    int8_path = args.output_dir / f"{stem}_int8.onnx"

    print(f"Exporting FP32 ONNX from {args.weights} -> {fp32_path}")
    export_fp32_onnx(
        weights_path=args.weights,
        fp32_out=fp32_path,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        dynamic_axes=args.dynamic_axes,
    )

    print(f"Quantizing ({mode}) -> {int8_path}")
    quantize_onnx_int8(
        fp32_onnx=fp32_path,
        int8_onnx=int8_path,
        quant_mode=mode,
        calib_dir=args.calib_dir,
        imgsz=args.imgsz,
        max_calib_images=args.max_calib_images,
        per_channel=not args.per_tensor,
    )

    fp32_mb = fp32_path.stat().st_size / (1024**2)
    int8_mb = int8_path.stat().st_size / (1024**2)
    print(f"Done! FP32: {fp32_mb:.2f} MB | INT8: {int8_mb:.2f} MB -> {int8_path}")

    if args.verify:
        stats = verify_onnx_model(fp32_path, int8_path, imgsz=args.imgsz)
        print(f"Verification: {stats}")

    if not args.keep_fp32 and fp32_path.exists():
        fp32_path.unlink()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
