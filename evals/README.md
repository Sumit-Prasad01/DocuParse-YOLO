# Training & Evaluation Results

Committed summary artifacts from the Kaggle 2×T4 `half`-slice training run (`doclayout_y11s_v1`) and held-out DocLayNet v1.2 test-subset evaluation (2,500 pages). Model checkpoints (`.pt`) remain excluded via `.gitignore`.

## Directory Layout

- `train/`
  - `args.yaml`: Training arguments and document-safe augmentation settings.
  - `results.csv`: Per-epoch training/validation metrics (25 epochs).
  - `stats.json`: Page counts per split and document category (`train`, `val`, `test`).
  - `test_eval.json`: Post-training test evaluation on the full `half`-mode test split (4,999 pages).
- `eval/`
  - `eval.json` & `eval.md`: Overall and per-class test-subset comparison (`doclayout_y11s_v1` vs. `yolov11s-doclaynet` baseline).
  - `per_category_eval.csv`: `mAP50-95` and `mAP50` broken down by DocLayNet `doc_category`.
  - `per_class_comparison.png`: Grouped per-class `mAP50-95` bar chart.
  - `plots/`: Ultralytics curves (`BoxF1_curve.svg`, `BoxP_curve.svg`, `BoxPR_curve.svg`, `BoxR_curve.svg`), confusion matrices, and sample validation batch predictions for both models.

## Summary Comparison (`eval/eval.md`)

| Metric | `doclayout_y11s_v1` | `yolov11s-doclaynet (baseline)` |
|---|---:|---:|
| **mAP50-95 (all)** | **0.732** | **0.737** |
| mAP50 (all) | 0.885 | 0.902 |
| mAP75 (all) | 0.803 | 0.786 |
| Precision | 0.878 | 0.880 |
| Recall | 0.815 | 0.840 |
| Speed (FPS on T4) | 68.3 | 67.1 |
