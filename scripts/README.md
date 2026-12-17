# Utility Scripts

Standalone scripts for exporting the trained YOLO11 checkpoint to INT8 ONNX and publishing model artifacts to Hugging Face Hub.

## Prerequisites

Make sure dependencies from [requirements.txt](../requirements.txt) (including `onnx`, `onnxruntime`, and `onnxslim`) are installed:

```bash
pip install -r requirements.txt
```

For Hugging Face uploads, authenticate once or set `HF_TOKEN`:

```bash
huggingface-cli login
# or in PowerShell:
$env:HF_TOKEN = "hf_..."
```

---

## 1. Export to INT8 ONNX (`export_onnx_int8.py`)

### Dynamic INT8 Quantization (No Calibration Images Required)

```bash
python scripts/export_onnx_int8.py \
  --weights artifacts/train/output_bundel/doclayout_y11s_v1.pt \
  --output-dir artifacts/export \
  --verify
```

### Static INT8 (QDQ) Quantization (Recommended with Document Calibration Images)

```bash
python scripts/export_onnx_int8.py \
  --weights artifacts/train/output_bundel/doclayout_y11s_v1.pt \
  --calib-dir data/doclaynet/images/val \
  --max-calib-images 100 \
  --keep-fp32 \
  --verify
```

Outputs `doclayout_y11s_v1_int8.onnx` (and `doclayout_y11s_v1.onnx` when `--keep-fp32` is passed).

---

## 2. Push Model to Hugging Face Hub (`push_to_hf.py`)

### Dry Run (Preview Staged Files & Generated Model Card Locally)

```bash
python scripts/push_to_hf.py \
  --repo-id <your-hf-username>/docuparse-yolo11s-doclaynet \
  --onnx artifacts/export/doclayout_y11s_v1_int8.onnx \
  --dry-run
```

### Upload to Hugging Face Hub

```bash
python scripts/push_to_hf.py \
  --repo-id <your-hf-username>/docuparse-yolo11s-doclaynet \
  --weights artifacts/train/output_bundel/doclayout_y11s_v1.pt \
  --onnx artifacts/export/doclayout_y11s_v1_int8.onnx \
  --evals-dir evals
```
