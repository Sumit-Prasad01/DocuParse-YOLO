# DocuParse-YOLO

Modular YOLO11 document layout detection pipeline for **DocLayNet v1.2** (11 layout classes), converted from the Kaggle 2×T4 training and evaluation notebooks.

## Project Structure

```text
DocuParse-YOLO/
├── configs/
│   ├── train.yaml                 # Training & dataset hyperparameters
│   └── eval.yaml                  # Evaluation & failure-analysis config
├── docs/
│   ├── ARCHITECTURE.md            # System architecture & pipeline diagrams
│   └── EVALUATION_REPORT.md       # Detailed training & evaluation report
├── src/docuparse/
│   ├── config.py                  # Constants (CLASSES, COLORS) & YAML dataclasses
│   ├── env.py                     # Kaggle/local path resolution, GPU/DDP detection
│   ├── data/
│   │   ├── doclaynet.py           # Parquet -> YOLO conversion & split plans
│   │   └── visualize.py           # GT box loading & visual grid rendering
│   ├── training/
│   │   ├── trainer.py             # Multi-GPU DDP training & resume support
│   │   └── bundler.py             # Post-train test eval, output_bundle & zipping
│   ├── evaluation/
│   │   ├── discovery.py           # SHA-256 checkpoint discovery & HF baseline
│   │   ├── evaluator.py           # Test eval, eval.json/eval.md & per-category CSV
│   │   └── analysis.py            # Per-class plots & hardest-page failure analysis
│   └── cli/
│       ├── prepare.py             # `docuparse-prepare`
│       ├── train.py               # `docuparse-train`
│       └── evaluate.py            # `docuparse-eval`
├── tests/                         # Unit tests
├── notebooks/                     # Original Kaggle notebooks
├── trained_notebooks/             # Executed Kaggle notebooks
├── evals/                         # Git-tracked training & evaluation results
├── artifacts/                     # Raw local training & evaluation outputs (gitignored)
└── logs/                          # Run logs
```

## Installation

```bash
pip install -e .
```

## Usage

### 1. Prepare DocLayNet v1.2 Dataset

```bash
docuparse-prepare --mode half --visualize
```

### 2. Train YOLO11

```bash
docuparse-train --config configs/train.yaml
```

Common overrides:

```bash
docuparse-train --config configs/train.yaml --name doclayout_y11s_v1 --data-mode subset --epochs 25
```

### 3. Evaluate & Compare Against Public Baseline

```bash
docuparse-eval --config configs/eval.yaml --model doclayout_y11s_v1=artifacts/train/output_bundel/doclayout_y11s_v1.pt
```

Or auto-discover `.pt` checkpoints under a directory:

```bash
docuparse-eval --config configs/eval.yaml --search-dir artifacts/train
```

## Documentation & Evaluation Highlights ([evals/eval/eval.md](evals/eval/eval.md))

- **[System Architecture](docs/ARCHITECTURE.md)** — End-to-end pipeline, module layout, streaming Parquet conversion, DDP training, and evaluation architecture.
- **[Detailed Evaluation Report](docs/EVALUATION_REPORT.md)** — Epoch convergence, per-class metrics, category breakdown, and baseline comparisons.

Evaluated on the DocLayNet v1.2 test subset (`imgsz=1024`):

| Model | mAP50-95 | mAP50 | mAP75 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `doclayout_y11s_v1` | 0.732 | 0.885 | 0.803 | 0.878 | 0.815 |
| `yolov11s-doclaynet (baseline)` | 0.737 | 0.902 | 0.786 | 0.880 | 0.840 |
