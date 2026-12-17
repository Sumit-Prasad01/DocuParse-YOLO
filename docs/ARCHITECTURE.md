# DocuParse-YOLO — System Architecture

DocuParse-YOLO is a modular document layout detection pipeline built around **YOLO11** and **DocLayNet v1.2** (11 layout classes). It converts Hugging Face Parquet shards into YOLO format, trains across single or multi-GPU (2×T4 DDP) environments with document-safe augmentations, packages training artifacts cleanly, and runs multi-model evaluation with per-category and failure-case analysis.

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    HF["Hugging Face Hub\n(docling-project/DocLayNet-v1.2)"] -->|"Stream 1 Parquet shard\nat a time"| CONV["Parquet-to-YOLO Converter\n(docuparse.data.doclaynet)"]
    CONV -->|"Decode RGB JPEG (q=90)\nNormalize bboxes (cls 0..10)"| DATA["YOLO Dataset\n(/tmp/doclaynet or data/doclaynet)\nimages/, labels/, data.yaml, stats.json"]
    CONV -->|"Unlink parquet immediately\n(disk quota safe)"| CLEAN["Temp Parquet Deleted"]

    CFG["YAML / CLI Config\n(configs/train.yaml)"] --> TRAIN["DDP Trainer\n(docuparse.training.trainer)"]
    DATA --> TRAIN
    TRAIN -->|"2x T4 DDP (batch=16, imgsz=1024)\nAMP FP16 + Document-Safe Augs"| RUNS["Run Artifacts\n(runs/doclayout_y11s_v1/weights/best.pt)"]

    RUNS --> BUNDLE["Artifact Bundler\n(docuparse.training.bundler)"]
    BUNDLE -->|"Copy weights, args, csv, stats\n+ quick test_eval.json"| OUT["output_bundle/"]

    OUT --> DISC["Checkpoint Discovery\n(SHA-256 deduplication)"]
    BL["Public Baseline\n(hantian/yolo-doclaynet)"] --> DISC
    DATA --> EVAL["Test Evaluator\n(docuparse.evaluation.evaluator)"]
    DISC --> EVAL

    EVAL -->|"model.val(split='test')"| REP["Reports & Plots\n(eval.json, eval.md, per_class_comparison.png)"]
    EVAL -->|"Per doc_category .txt/.yaml"| CAT["Category Breakdown\n(per_category_eval.csv)"]
    EVAL -->|"Probe recall @ IoU>=0.5"| FAIL["Failure Analysis\n(hardest pages GT vs Pred PNGs)"]
```

---

## 2. Codebase Module Architecture

The repository separates configuration, environment abstraction, data conversion, training, evaluation, and CLI orchestration under `src/docuparse/`:

```mermaid
flowchart LR
    CLI["docuparse.cli\n(prepare, train, evaluate)"] --> CFG["docuparse.config\n(TrainConfig, EvalConfig, CLASSES)"]
    CLI --> ENV["docuparse.env\n(resolve_paths, GPU/DDP detection)"]
    CLI --> DATA["docuparse.data\n(doclaynet, visualize)"]
    CLI --> TRN["docuparse.training\n(trainer, bundler)"]
    CLI --> EVL["docuparse.evaluation\n(discovery, evaluator, analysis)"]

    TRN --> CFG
    TRN --> ENV
    EVL --> CFG
    EVL --> ENV
    EVL --> DATA
```

### Module Responsibilities

| Path | Responsibility | Key Symbols |
|---|---|---|
| [`configs/train.yaml`](../configs/train.yaml) | Default training, dataset slice, and augmentation config | `custom_model_name`, `data_mode`, `augmentations` |
| [`configs/eval.yaml`](../configs/eval.yaml) | Default evaluation, baseline, and failure-analysis config | `test_mode`, `include_public_baseline`, `iou_threshold` |
| [`src/docuparse/config.py`](../src/docuparse/config.py) | Shared schema constants and YAML-backed dataclasses | `CLASSES`, `COLORS`, `TrainConfig`, `EvalConfig` |
| [`src/docuparse/env.py`](../src/docuparse/env.py) | Kaggle vs. local path resolution, logger suppression, GPU/DDP setup | `resolve_paths`, `disable_external_loggers`, `select_train_device` |
| [`src/docuparse/data/doclaynet.py`](../src/docuparse/data/doclaynet.py) | Shard planning, streaming Parquet conversion, `data.yaml` writer | `build_plan`, `convert_shard`, `prepare_dataset`, `prepare_test_dataset` |
| [`src/docuparse/data/visualize.py`](../src/docuparse/data/visualize.py) | YOLO GT box parsing, color-coded drawing, sample grids | `load_gt_boxes`, `draw_boxes`, `save_sample_grid` |
| [`src/docuparse/training/trainer.py`](../src/docuparse/training/trainer.py) | DDP/single-GPU training, read-only resume copy, CSV summary | `train_model`, `resolve_batch_size`, `summarize_training_csv` |
| [`src/docuparse/training/bundler.py`](../src/docuparse/training/bundler.py) | Post-train test eval, `output_bundle/` assembly, ONNX & zip export | `run_quick_test_eval`, `bundle_outputs`, `archive_directory` |
| [`src/docuparse/evaluation/discovery.py`](../src/docuparse/evaluation/discovery.py) | SHA-256 checkpoint deduplication and HF baseline download | `discover_checkpoints`, `resolve_models`, `sha256_file` |
| [`src/docuparse/evaluation/evaluator.py`](../src/docuparse/evaluation/evaluator.py) | Test-split evaluation, `eval.json`/`eval.md` export, domain breakdown | `evaluate_models`, `write_eval_reports`, `evaluate_by_category` |
| [`src/docuparse/evaluation/analysis.py`](../src/docuparse/evaluation/analysis.py) | Comparison table, per-class chart, hardest-page mining | `box_iou`, `plot_per_class_comparison`, `find_hardest_pages` |
| [`src/docuparse/cli/`](../src/docuparse/cli/) | Console script entry points | `docuparse-prepare`, `docuparse-train`, `docuparse-eval` |

---

## 3. Data Ingestion & Storage Design

### 3.1 Storage Isolation (Kaggle & Local)

On Kaggle, `/kaggle/working` has a ~19.5 GB output quota while `/tmp` provides large ephemeral space. `resolve_paths()` automatically routes intermediate datasets to `/tmp`:

| Artifact Type | Kaggle Path | Local Path |
|---|---|---|
| Raw Parquet (ephemeral) | `/tmp/doclaynet_raw` | `./raw` |
| Converted YOLO Dataset | `/tmp/doclaynet` (or `/tmp/doclaynet_eval`) | `./data/doclaynet` |
| Per-Category Split Lists | `/tmp/doclaynet_cat_splits` | `./tmp_cat_splits` |
| Training Runs & Weights | `/kaggle/working/runs` | `./runs` |
| Clean Export Bundle | `/kaggle/working/output_bundle` | `./output_bundle` |
| Evaluation Reports & Plots | `/kaggle/working/results` | `./results` |

### 3.2 Streaming Shard Conversion Sequence

```mermaid
sequenceDiagram
    participant CLI as prepare_dataset / prepare_test_dataset
    participant HF as Hugging Face Hub
    participant PQ as pyarrow.parquet
    participant Pool as ThreadPoolExecutor(4)
    participant Disk as YOLO Dataset Dir

    loop For each shard in plan
        CLI->>HF: hf_hub_download(shard -> raw_dir)
        HF-->>CLI: local .parquet path
        CLI->>PQ: ParquetFile.read_row_group()
        loop For each row matching stride
            CLI->>CLI: convert_bboxes_to_yolo(x,y,w,h -> cx,cy,bw,bh)
            CLI->>Pool: submit(img_bytes, jpg_path, txt_path)
            Pool->>Disk: Write RGB JPEG (q=90) + YOLO .txt
        end
        CLI->>Disk: unlink(.parquet) immediately
    end
    CLI->>Disk: Write data.yaml (absolute path) + stats.json
```

### 3.3 Dataset Slice Modes (`build_plan`)

| Mode | Train Shards | Val Shards | Test Shards | Intended Use |
|---|---|---|---|---|
| `subset` | 9 (`0, 8, ..., 64`, stride 1) | 3 (`0, 3, 6`, stride 3) | 3 (`0, 2, 4`, stride 1) | Fast iteration (~9.6k train; skips patents in train) |
| `half` | 36 (even shards, stride 1) | 7 (all, stride 2) | 6 (all, stride 1) | Balanced training covering all 6 doc categories (~34.7k train) |
| `full` | 72 (all, stride 1) | 7 (all, stride 1) | 6 (all, stride 1) | Maximum recall across full DocLayNet (~69k train) |

### 3.4 11-Class Layout Schema (`DocLayNet category_id 1..11` → `YOLO 0..10`)

| ID | Class Name | Visualization Hex | ID | Class Name | Visualization Hex |
|---:|---|---|---:|---|---|
| 0 | `Caption` | `#e6194b` | 6 | `Picture` | `#4363d8` |
| 1 | `Footnote` | `#911eb4` | 7 | `Section-header` | `#f032e6` |
| 2 | `Formula` | `#f58231` | 8 | `Table` | `#ffe119` |
| 3 | `List-item` | `#3cb44b` | 9 | `Text` | `#42d4f4` |
| 4 | `Page-footer` | `#808080` | 10 | `Title` | `#000075` |
| 5 | `Page-header` | `#808080` | | | |

---

## 4. Model & Training Pipeline Architecture

### 4.1 YOLO11s Network & DDP Execution

- **Backbone + Neck + Head**: `YOLO11s` (`Conv` + `C3k2` + `SPPF` + `C2PSA` backbone; `Upsample`/`Concat`/`C3k2` PANet-style neck; multi-scale `Detect` head on feature maps `[16, 19, 22]` for `nc=11`).
- **Parameters**: `9,432,049` trainable parameters (`21.7` GFLOPs), fusing at inference to `100` layers, `9,417,057` parameters (`21.4` GFLOPs).
- **DDP Initialization**: Base weights (`yolo11s.pt`) are loaded in the main process before spawning ranks; `data.yaml` uses an absolute `path:` so DDP subprocesses resolve images reliably.
- **Read-Only Resume Safety**: If `resume_checkpoint` points to a read-only input directory (e.g., `/kaggle/input/.../last.pt`), `train_model()` copies it into writable `runs/<name>/weights/last.pt` before invoking `model.train(resume=True)`.

### 4.2 Document-Safe Augmentation Policy

| Augmentation | Value | Rationale for Document Pages |
|---|---:|---|
| `fliplr` | `0.0` | Horizontal mirroring reverses reading direction and text layout semantics |
| `flipud` | `0.0` | Vertical flipping breaks header/footer vertical priors (`Page-header` vs `Page-footer`) |
| `degrees` | `0.0` | Rotation breaks axis-aligned document columns and table grids |
| `hsv_h` | `0.0` | Preserves color semantics in figures and highlighted tables |
| `hsv_s` / `hsv_v` | `0.2` / `0.3` | Simulates scan contrast and paper brightness variations |
| `scale` / `translate` | `0.25` / `0.05` | Mild scale/margin jitter without clipping edge headers/footers |
| `mosaic` / `close_mosaic` | `1.0` / `3` | Multi-page composition early; disabled for last 3 epochs for exact box boundaries |

---

## 5. Evaluation & Failure-Analysis Architecture

```mermaid
flowchart TD
    IN["Search Roots\n(/kaggle/input, work_dir, --search-dir)"] --> DIS["discover_checkpoints()\nSkip yolo11*.pt, last.pt, epoch*.pt\nDeduplicate via SHA-256"]
    HF["Hugging Face\nhantian/yolo-doclaynet"] --> RES["resolve_models()"]
    DIS --> RES

    RES --> VAL["evaluate_models()\nUltralytics val(split='test', imgsz=1024, half=True)"]
    VAL --> RPT["eval.json + eval.md\n+ per_class_comparison.png"]

    RES --> CAT["evaluate_by_category()\nGroup test images by {doc_category}_{hash}.jpg"]
    CAT --> CSV["per_category_eval.csv"]

    RES --> PRB["find_hardest_pages()\nSample up to 200 pages\nScore GT recall @ IoU >= 0.5"]
    PRB --> VIS["render_qualitative_comparisons()\nSide-by-side GT vs model PNGs"]
```

---

## 6. CLI & Committed Artifact Reference

### 6.1 Entry Points (`pyproject.toml` / `setup.py`)

| Command | Module | Purpose |
|---|---|---|
| `docuparse-prepare` | `docuparse.cli.prepare:main` | Download and convert `DocLayNet-v1.2` (`subset`, `half`, `full`, or `--test-only`) |
| `docuparse-train` | `docuparse.cli.train:main` | Prepare data, train/resume YOLO11, run quick test check, bundle artifacts |
| `docuparse-eval` | `docuparse.cli.evaluate:main` | Discover checkpoints, compare against HF baseline, run category & failure analysis |

### 6.2 Git-Tracked Results (`evals/`)

Git-friendly evaluation and training artifacts (excluding binary `.pt` checkpoints ignored by `.gitignore`) are archived under [`evals/`](../evals/):
- `evals/train/`: `args.yaml`, `results.csv`, `stats.json`, `test_eval.json`
- `evals/eval/`: `eval.json`, `eval.md`, `per_category_eval.csv`, `per_class_comparison.png`, and per-model curves/confusion matrices under `evals/eval/plots/`.
