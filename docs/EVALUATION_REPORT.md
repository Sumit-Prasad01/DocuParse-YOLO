# DocuParse-YOLO — Detailed Evaluation Report

This report documents the end-to-end training dynamics, validation metrics, and held-out test evaluation of **`doclayout_y11s_v1`** (YOLO11s fine-tuned on DocLayNet v1.2) compared against the public **`hantian/yolo-doclaynet`** (`yolov11s-doclaynet`) full-dataset baseline.

All figures in this report are sourced directly from the recorded logs and artifacts in [`evals/`](../evals/) and [`logs/train/`](../logs/train/).

---

## 1. Executive Summary

- **`doclayout_y11s_v1`** was trained from COCO-pretrained `yolo11s.pt` weights on the **`half` slice** of DocLayNet v1.2 (**34,688** training pages across 36 of 72 shards; **3,248** validation pages) for **25 epochs** at `1024×1024` resolution on **2× NVIDIA Tesla T4** GPUs (`4.763 hours`).
- On the **2,500-page held-out test subset** (`3` of `6` test shards), `doclayout_y11s_v1` achieves **`0.7315` mAP50-95** and **`0.8033` mAP75**, coming within **0.0052 mAP50-95** of the full-DocLayNet baseline (`0.7367`), while **outperforming the baseline on mAP75 (`+0.0177`)**, **Page-footer (`+0.1047`)**, **Page-header (`+0.0606`)**, and **inference throughput (`68.3` vs `67.1` FPS)**.
- On the **full `half`-mode test split** (**4,999** pages, **66,531** instances), `doclayout_y11s_v1` scores **`0.7289` mAP50-95**, **`0.8866` mAP50**, **`0.8633` Precision**, and **`0.8235` Recall**.

---

## 2. Dataset & Experimental Setup

### 2.1 Dataset Splits (`DocLayNet v1.2`)

Training used the `half` plan (`36` even-numbered train shards, all `7` validation shards at stride 2, and all `6` test shards), covering all six DocLayNet document categories. Standalone comparative evaluation used the `subset` test plan (`3` test shards: `00000`, `00002`, `00004`).

| Document Category | Train (`half`) | Val (`half`) | Test (`half` / full 6 shards) | Test (`subset` / 3 shards) |
|---|---:|---:|---:|---:|
| `financial_reports` | 11,249 | 873 | 1,755 | 834 |
| `manuals` | 6,781 | 927 | 802 | 552 |
| `scientific_articles` | 6,446 | 472 | 943 | 778 |
| `laws_and_regulations` | 5,229 | 559 | 784 | 146 |
| `patents` | 2,889 | 249 | 442 | 187 |
| `government_tenders` | 2,094 | 168 | 273 | 3 |
| **Total Pages** | **34,688** | **3,248** | **4,999** | **2,500** |

> **Note on `government_tenders` in the 3-shard test subset:** Because `DocLayNet-v1.2` shards group documents sequentially, shards `0, 2, 4` contain only **3 pages** of `government_tenders`, whereas the full 6-shard test split contains **273 pages**.

### 2.2 Hardware, Software & Training Configuration

| Parameter / Component | Value |
|---|---|
| Hardware | 2× NVIDIA Tesla T4 (`14,912 MiB` VRAM each) |
| Peak Training VRAM | `6.54 GB` per GPU |
| Runtime Stack | `Ultralytics 8.4.241`, `PyTorch 2.11.0+cu130`, `Python 3.13.16` |
| Model Architecture | `YOLO11s` (`181` layers / `9,432,049` params; `100` fused layers / `9,417,057` params, `21.4` GFLOPs) |
| Initialization | `yolo11s.pt` (`493/499` COCO pretrained weights transferred; `nc=80 -> 11`) |
| Training Strategy | PyTorch DDP (`device=[0, 1]`), AMP FP16 (`amp=True`), `batch=16` (8/GPU), `imgsz=1024`, `workers=2`/rank |
| Optimizer & Schedule | `MuSGD(lr=0.01, momentum=0.9)`, `cos_lr=True`, `warmup_epochs=3.0`, `25` epochs (`4.763 hours`) |
| Document-Safe Augmentations | `fliplr=0.0`, `flipud=0.0`, `degrees=0.0`, `hsv_h=0.0`, `hsv_s=0.2`, `hsv_v=0.3`, `scale=0.25`, `translate=0.05`, `mosaic=1.0`, `close_mosaic=3` |

---

## 3. Training Progression & Convergence (`results.csv`)

### 3.1 Key Epoch Milestones

| Epoch | Elapsed (s) | Train Box Loss | Train Cls Loss | Train DFL Loss | Val Precision | Val Recall | Val mAP50 | Val mAP50-95 | Notes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 768.8 | 1.0152 | 1.2534 | 1.0895 | 0.7714 | 0.6942 | 0.7694 | 0.5462 | Warmup start |
| 2 | 1,481.5 | 0.7914 | 0.8133 | 0.9415 | 0.7163 | 0.6444 | 0.7055 | 0.4866 | Warmup LR ramp transient |
| 5 | 3,538.0 | 0.6337 | 0.6712 | 0.9033 | 0.8409 | 0.7789 | 0.8555 | 0.6486 | Post-warmup stabilization |
| 10 | 6,953.5 | 0.5027 | 0.5390 | 0.8742 | 0.8814 | 0.8389 | 0.9063 | 0.7246 | Crosses `0.90` mAP50 |
| 15 | 10,376.3 | 0.4367 | 0.4685 | 0.8594 | 0.8938 | 0.8543 | 0.9176 | **0.7441** | Peak `mAP50-95` during training |
| 20 | 13,797.3 | 0.3859 | 0.4109 | 0.8478 | 0.9001 | 0.8610 | 0.9200 | 0.7362 | Late cosine decay |
| 22 | 15,167.9 | 0.3721 | 0.3869 | 0.8445 | 0.8938 | 0.8641 | **0.9210** | 0.7373 | Peak `mAP50` |
| 23 | 15,829.3 | 0.4066 | 0.3373 | 0.7827 | 0.8896 | **0.8664** | 0.9202 | 0.7368 | Mosaic disabled (`close_mosaic=3`) |
| 25 | 17,146.0 | 0.3956 | 0.3279 | 0.7802 | 0.8933 | 0.8625 | 0.9186 | 0.7358 | Final epoch (`4.763 h` total) |

```mermaid
xychart-beta
    title "Validation mAP Progression Across Epochs (DocLayNet Val Split)"
    x-axis "Epoch" [1, 2, 5, 8, 10, 13, 15, 18, 20, 22, 25]
    y-axis "Score" 0.45 --> 0.95
    line "mAP50" [0.769, 0.705, 0.856, 0.884, 0.906, 0.915, 0.918, 0.918, 0.920, 0.921, 0.919]
    line "mAP50-95" [0.546, 0.487, 0.649, 0.687, 0.725, 0.725, 0.744, 0.732, 0.736, 0.737, 0.736]
```

### 3.2 Final `best.pt` Validation Split Breakdown (`3,248` Images / `50,393` Instances)

Measured by Ultralytics post-training validation on the fused `best.pt` checkpoint (`0.4 ms` preprocess, `6.2 ms` inference, `0.8 ms` postprocess per image):

| Class | Val Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **All Classes** | **3,248** | **50,393** | **0.891** | **0.856** | **0.917** | **0.738** |
| `Caption` | 539 | 880 | 0.929 | 0.869 | 0.945 | 0.848 |
| `Picture` | 740 | 1,402 | 0.872 | 0.865 | 0.922 | 0.833 |
| `Table` | 742 | 1,130 | 0.887 | 0.849 | 0.911 | 0.836 |
| `Text` | 2,870 | 24,800 | 0.919 | 0.924 | 0.961 | 0.819 |
| `List-item` | 884 | 6,961 | 0.910 | 0.893 | 0.930 | 0.803 |
| `Title` | 79 | 158 | 0.780 | 0.741 | 0.826 | 0.720 |
| `Page-header` | 1,798 | 3,316 | 0.925 | 0.864 | 0.950 | 0.692 |
| `Section-header` | 2,251 | 7,839 | 0.922 | 0.895 | 0.949 | 0.652 |
| `Formula` | 274 | 967 | 0.891 | 0.715 | 0.882 | 0.651 |
| `Page-footer` | 2,576 | 2,790 | 0.916 | 0.943 | 0.960 | 0.640 |
| `Footnote` | 97 | 150 | 0.846 | 0.853 | 0.857 | 0.627 |

---

## 4. Test-Split Evaluation & Baseline Comparison

### 4.1 Overall Metrics Comparison

Two complementary test evaluations were recorded:
1. **3-Shard Test Subset (`2,500` pages, single T4 FP16)** — direct side-by-side comparison against `hantian/yolo-doclaynet` (`eval.json`).
2. **Full 6-Shard Test Split (`4,999` pages, `66,531` instances, single T4 FP16)** — full test verification right after training (`test_eval.json`).

| Metric | `doclayout_y11s_v1` (3-shard subset) | `yolov11s-doclaynet` Baseline (3-shard subset) | Delta (`v1 - Baseline`) | `doclayout_y11s_v1` (Full 6 shards) |
|---|---:|---:|---:|---:|
| **mAP50-95** | **0.7315** | **0.7367** | -0.0052 | 0.7289 |
| **mAP50** | 0.8847 | **0.9019** | -0.0172 | 0.8866 |
| **mAP75** | **0.8033** | 0.7856 | **+0.0177** | — |
| **Precision** | 0.8784 | **0.8800** | -0.0016 | 0.8633 |
| **Recall** | 0.8150 | **0.8400** | -0.0250 | 0.8235 |
| **Preprocess (ms/img)** | 2.17 | 2.17 | 0.00 | 1.90 |
| **Inference (ms/img)** | **11.71** | 12.03 | **-0.32** | 11.60 |
| **Postprocess (ms/img)** | 0.76 | **0.71** | +0.05 | 0.60 |
| **Throughput (FPS)** | **68.3** | 67.1 | **+1.2** | 70.9 (from `14.1 ms` total) |
| **Eval Wall Time (s)** | 60.9 | 45.5 | +15.4 | ~82 |

> **Tighter Box Localization (`mAP75`):** Although the baseline leads slightly in `mAP50` (`+0.0172`) and `Recall` (`+0.0250`), `doclayout_y11s_v1` beats the baseline on **`mAP75` by `+0.0177` (`0.8033` vs `0.7856`)**, indicating sharper bounding-box alignment at strict IoU thresholds.

### 4.2 Per-Class `mAP50-95` Comparison

| Class | `doclayout_y11s_v1` (Subset) | `yolov11s-doclaynet` Baseline (Subset) | Delta (`v1 - Baseline`) | `doclayout_y11s_v1` (Full 6 shards) |
|---|---:|---:|---:|---:|
| `Text` | 0.8442 | **0.8459** | -0.0017 | 0.8441 |
| `List-item` | 0.7989 | **0.8078** | -0.0089 | 0.7921 |
| `Table` | 0.7935 | **0.8159** | -0.0224 | 0.8393 |
| `Title` | 0.7574 | **0.7972** | -0.0398 | 0.7439 |
| `Page-header` | **0.7534** | 0.6928 | **+0.0606** | 0.7279 |
| `Caption` | 0.7447 | **0.7821** | -0.0374 | 0.7099 |
| `Picture` | 0.7378 | **0.7836** | -0.0458 | 0.7350 |
| `Section-header` | 0.6978 | **0.7018** | -0.0040 | 0.7067 |
| `Formula` | 0.6766 | **0.7097** | -0.0331 | 0.6553 |
| `Page-footer` | **0.6635** | 0.5588 | **+0.1047** | 0.6183 |
| `Footnote` | 0.5792 | **0.6077** | -0.0285 | 0.6448 |

![Per-Class DocLayNet Test mAP50-95 Comparison](../evals/eval/per_class_comparison.png)

---

## 5. Document-Category Breakdown (`per_category_eval.csv`)

Evaluating each document domain independently on the 3-shard test subset highlights domain-specific generalization gaps:

| Document Category | Pages | `doclayout_y11s_v1` mAP50-95 | Baseline mAP50-95 | Delta (`mAP50-95`) | `doclayout_y11s_v1` mAP50 | Baseline mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| `scientific_articles` | 778 | **0.8434** | 0.8326 | **+0.0108** | 0.9576 | **0.9637** |
| `patents` | 187 | 0.7456 | **0.7824** | -0.0368 | 0.8330 | **0.8876** |
| `laws_and_regulations` | 146 | 0.7346 | **0.7573** | -0.0227 | 0.8254 | **0.8566** |
| `manuals` | 552 | 0.5870 | **0.6261** | -0.0391 | 0.7417 | **0.8136** |
| `government_tenders` | 3 | 0.5331 | **0.6713** | -0.1382 | 0.8558 | **0.8842** |
| `financial_reports` | 834 | 0.5006 | **0.5179** | -0.0173 | 0.6604 | **0.6943** |

```mermaid
xychart-beta
    title "mAP50-95 by Document Category (3-Shard Test Subset)"
    x-axis ["scientific", "patents", "laws", "manuals", "tenders (n=3)", "financial"]
    y-axis "mAP50-95" 0.40 --> 0.90
    bar "doclayout_y11s_v1" [0.8434, 0.7456, 0.7346, 0.5870, 0.5331, 0.5006]
    bar "baseline" [0.8326, 0.7824, 0.7573, 0.6261, 0.6713, 0.5179]
```

### Domain Observations
1. **`scientific_articles` is the strongest domain (`0.8434` mAP50-95)** — `doclayout_y11s_v1` outperforms the public baseline by **`+0.0108`** across 778 pages.
2. **`financial_reports` is the hardest domain for both models (`0.5006` vs `0.5179`)**, despite having the largest share of training pages (`11,249`), reflecting dense multi-column tables, nested footnotes, and tightly packed numeric blocks.
3. **`manuals` and `patents`** show the widest mid-sample recall gap (`-0.0719` mAP50 on manuals; `-0.0546` mAP50 on patents), where the full-dataset baseline benefits from seeing the other 50% of training shards.

---

## 6. Visual Curves, Confusion Matrices & Batch Predictions

### 6.1 Precision-Recall & Normalized Confusion Matrices

| `doclayout_y11s_v1` | `yolov11s-doclaynet` (Baseline) |
|---|---|
| ![v1 PR Curve](../evals/eval/plots/doclayout_y11s_v1/BoxPR_curve.svg) | ![Baseline PR Curve](../evals/eval/plots/yolov11s-doclaynet__baseline_/BoxPR_curve.svg) |
| ![v1 Normalized Confusion Matrix](../evals/eval/plots/doclayout_y11s_v1/confusion_matrix_normalized.svg) | ![Baseline Normalized Confusion Matrix](../evals/eval/plots/yolov11s-doclaynet__baseline_/confusion_matrix_normalized.svg) |

### 6.2 Sample Validation Batch Predictions vs. Ground Truth

| Ground Truth (`val_batch0`) | `doclayout_y11s_v1` Predictions | Baseline Predictions |
|---|---|---|
| ![GT Batch 0](../evals/eval/plots/doclayout_y11s_v1/val_batch0_labels.jpg) | ![v1 Pred Batch 0](../evals/eval/plots/doclayout_y11s_v1/val_batch0_pred.jpg) | ![Baseline Pred Batch 0](../evals/eval/plots/yolov11s-doclaynet__baseline_/val_batch0_pred.jpg) |

---

## 7. Key Takeaways & Next-Iteration Recommendations

1. **Train on `full` (72 shards) and extend epochs (`40–50`)**: Using only half the training shards for 25 epochs already matched within `0.0052` mAP50-95 and beat the baseline on `mAP75` (`+0.0177`). Moving to `data_mode: full` directly addresses the `-0.0250` recall gap and improves `manuals`, `patents`, and rare classes (`Footnote` / `Title` / `Formula`).
2. **Use 6-shard (`test_mode: full`) evaluation for `government_tenders`**: The 3-shard subset only samples 3 `government_tenders` pages; full-test evaluation (`273` tenders pages) eliminates small-sample variance.
3. **Target `financial_reports` & `Formula` / `Footnote`**: Consider `yolo11m` (`batch=8` at `imgsz=1024`) or higher input resolution (`1280`) for dense financial tables and small inline formulas/footnotes.
