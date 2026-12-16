# Kaggle Notebooks (2× NVIDIA T4)

Kaggle notebooks mirroring [prepare_data.py](../prepare_data.py), [train.py](../train.py), and [evaluate.py](../evaluate.py) for multi-GPU training and evaluation of the YOLO11 DocLayNet layout detector.

## Notebooks

1. **[01_train_doclaynet_kaggle_2xt4.ipynb](01_train_doclaynet_kaggle_2xt4.ipynb)**
   - **Kaggle Settings**: Accelerator = `GPU T4 x2`, Internet = `On`.
   - Assumes a fresh/clean repo (no pre-existing `data/`, `models/`, or `runs/`).
   - Downloads & converts DocLayNet v1.2 into `/tmp/doclaynet` (keeps `/kaggle/working` well under Kaggle's ~19.5 GB output quota).
   - Supports `"subset"` (exact 1/8 slice from `prepare_data.py`), `"half"` (36 shards, includes patents), or `"full"` (all 72 shards).
   - Configurable `CUSTOM_MODEL_NAME` (default `doclayout_y11s_v1`) and `BASE_MODEL` (`"yolo11s.pt"` for COCO-pretrained init or `"yolo11s.yaml"` for random-init from scratch).
   - Trains across both T4 GPUs via Ultralytics DDP (`device=[0, 1]`, global `batch=16` = 8/GPU, `imgsz=1024`, `amp=True`, `cache=False`) with the document-safe augmentations from `train.py`.
   - Saves `<CUSTOM_MODEL_NAME>.pt`, `last.pt`, `results.csv`, and plots under `/kaggle/working/output_bundle/`.

2. **[02_evaluate_doclaynet_kaggle.ipynb](02_evaluate_doclaynet_kaggle.ipynb)**
   - **Kaggle Settings**: Accelerator = `GPU T4 x2` (or `GPU T4` / `P100`), Internet = `On`.
   - Attach the output of Notebook 1 (`+ Add Input` → `Notebook Output`) or run in the same session.
   - Auto-discovers `.pt` checkpoints (deduplicated by SHA-256) and optionally downloads the public full-DocLayNet baseline (`hantian/yolo-doclaynet/yolov11s-doclaynet.pt`).
   - Evaluates on the held-out DocLayNet test split (`results/eval.json` & `results/eval.md`), breaks down `mAP50-95` by `doc_category`, and visualizes confusion matrices + worst-recall failure pages.
