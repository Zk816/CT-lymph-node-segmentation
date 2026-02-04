# Scripts

Scripts for training, evaluation, and data processing.

## Quick Start

### 1. Preprocess Data

```bash
# ver1: all lesions, ver2: mediastinal only
bash scripts/preprocess.sh ver1
bash scripts/preprocess.sh ver2
```

### 2. Train Models

**Segmentation models:**
```bash
bash scripts/train.sh <model> <version> [gpu_id]

# Examples
bash scripts/train.sh cst ver1          # CST-UNet on ver1, GPU 0
bash scripts/train.sh unet ver1 1       # UNet on ver1, GPU 1
bash scripts/train.sh transunet ver2 0  # TransUNet on ver2, GPU 0
```

Available models: `cst`, `unet`, `transunet`, `swin_unet`, `unetplusplus`

**Detection models:**
```bash
bash scripts/train_detection.sh <model> <config_name> [gpu_id]

# Examples
bash scripts/train_detection.sh yolo yolov8n_ver1     # YOLOv8n on ver1
bash scripts/train_detection.sh yolo yolo11n_ver2 1   # YOLO11n on ver2, GPU 1
bash scripts/train_detection.sh detr detr_ver1        # DETR on ver1
```

YOLO configs: `yolov8n_ver1`, `yolov8n_ver2`, `yolo11n_ver1`, `yolo11n_ver2`
DETR configs: `detr_ver1`, `detr_ver2`

### 3. Evaluate Models

**Segmentation (all models at once):**
```bash
bash scripts/evaluate.sh                            # Output to outputs/ver1
bash scripts/evaluate.sh --output-dir outputs/ver2  # Custom output directory
```

**Detection:**
```bash
bash scripts/evaluate_detection.sh <model> <config_name>

# Examples
bash scripts/evaluate_detection.sh yolo yolov8n_ver1
bash scripts/evaluate_detection.sh detr detr_ver1
```

### 4. Save Prediction Visualizations

```bash
python3 scripts/evaluate/save_predictions.py
python3 scripts/evaluate/save_predictions.py --model cst --version ver2
```

## Parallel Training

Train ver1 and ver2 on different GPUs at the same time:

```bash
bash scripts/parallel_train.sh <model> [--gpus 0,1]

# Examples
bash scripts/parallel_train.sh transunet             # GPUs 0,1
bash scripts/parallel_train.sh unet --gpus 2,3       # GPUs 2,3
```

## Validation

```bash
# Multi-seed training (3 seeds)
python scripts/validation/run_multi_seed_training.py --model cst --version ver1

# Cross-validation (5 folds)
python scripts/validation/run_cross_validation.py --model cst --version ver1 --folds 5
```

## Utilities

```bash
# Count model parameters from weights
python scripts/utils/count_parameters.py --from-weights

# Generate annotations
python scripts/utils/generate_annotations.py --version ver1
```

## Structure

```
scripts/
├── train.sh                       # Train segmentation (entry point)
├── train_detection.sh             # Train detection
├── evaluate.sh                    # Evaluate all segmentation models
├── evaluate_detection.sh          # Evaluate detection
├── preprocess.sh                  # Preprocess data
├── parallel_train.sh              # Parallel training
├── run_api.sh                     # Launch API server
├── train/                         # Training scripts
│   ├── train_segmentation.py      # Unified segmentation trainer
│   ├── train_detr.py              # DETR detection trainer
│   └── train_yolo.py              # YOLO detection trainer
├── evaluate/                      # Evaluation scripts
│   ├── evaluate_all_experiments.py # Evaluate all segmentation models
│   ├── save_predictions.py        # Save 2D/3D prediction visualizations
│   ├── evaluate_detr.py           # DETR detection evaluator
│   └── evaluate_yolo.py           # YOLO detection evaluator
├── preprocessing/                 # Preprocessing scripts
├── validation/                    # Cross-validation scripts
└── utils/                         # Utilities
```

## Config Files

- Training configs: `configs/training/segmentation/<model>.yaml`
- Detection configs: `configs/models/detection/<model>.yaml`
- Data configs: `configs/data/<version>.yaml`
