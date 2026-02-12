# CT Lymph Node Segmentation and Detection

Deep learning pipeline for automated lymph node segmentation and detection in CT scans. This repository contains the source code for training, evaluating, and deploying five segmentation architectures and two detection models on CT lymph node datasets.

## Models

### Segmentation

| Model | Architecture | Encoder | Config |
|-------|-------------|---------|--------|
| **CST-UNet** | Contextual Slice Transformer U-Net (proposed) | Custom CNN + Transformer | `configs/models/segmentation/cst_unet.yaml` |
| UNet | Standard U-Net | ResNet-50 (ImageNet) | `configs/models/segmentation/unet.yaml` |
| UNet++ | Nested U-Net with dense skip connections | ResNet-34 (ImageNet) | `configs/models/segmentation/unetplusplus.yaml` |
| TransUNet | Hybrid CNN-Transformer | ResNet + ViT | `configs/models/segmentation/transunet.yaml` |
| Swin-UNet | Swin Transformer U-Net | Swin-Tiny (ImageNet) | `configs/models/segmentation/swin_unet.yaml` |

### Detection

| Model | Architecture | Config |
|-------|-------------|--------|
| YOLO | YOLOv8 | `configs/models/detection/yolo.yaml` |
| DETR | DEtection TRansformer | `configs/models/detection/detr.yaml` |

## Dataset Versions

| Version | Description |
|---------|-------------|
| `ver1` | All lymph node lesions |
| `ver2` | Mediastinal lymph nodes only |

## Setup

### Requirements

- Python >= 3.10
- PyTorch >= 2.1.0 (CUDA 12.1)

```bash
# Install core dependencies
pip install -r requirements/base.txt

# For API server
pip install -r requirements/api.txt

# For development (testing, linting)
pip install -r requirements/dev.txt
```

### Data Preprocessing

Each dataset version has its own config (`configs/data/ver1.yaml`, `configs/data/ver2.yaml`) that defines dataset paths, preprocessing parameters, window level/width settings, and train/val/test split ratios.

```bash
# Run full preprocessing pipeline (NIFTI -> slices -> annotations -> splits)
bash scripts/preprocess.sh <version>

# Examples
bash scripts/preprocess.sh ver1
bash scripts/preprocess.sh ver2

# Skip the splitting step
bash scripts/preprocess.sh ver1 --skip-splitting
```

This will:
1. Load the config from `configs/data/<version>.yaml`
2. Extract 2.5D slices from NIFTI volumes with per-dataset window level/width
3. Generate annotations JSON
4. Split into train/val/test sets (unless `--skip-splitting` is passed)

## Training

All training is config-driven. Each model has a YAML config in `configs/training/segmentation/` that specifies paths, hyperparameters, and augmentation settings.

```bash
# Train a single model
bash scripts/train.sh <model> <version> [gpu_id]

# Examples
bash scripts/train.sh cst ver1
bash scripts/train.sh unet ver2 1
bash scripts/train.sh transunet ver1 0

# Train multiple models in parallel
bash scripts/parallel_train.sh
```

**Supported models:** `unet`, `unetplusplus`, `transunet`, `swin_unet`, `cst`

**Supported versions:** `ver1`, `ver2`

Checkpoints are saved to `experiments/<model>_<version>/weights/best_model.pth`.

## Evaluation

### Single Model

```bash
# Evaluate a single model
bash scripts/evaluate.sh <model> <version>

# Examples
bash scripts/evaluate.sh cst ver1
bash scripts/evaluate.sh unet ver2
```

### All Models

```bash
# Evaluate all models on all versions
bash scripts/evaluate.sh all

# Or use the Python script for comprehensive evaluation with size-stratified metrics
python3 scripts/evaluate_all_experiments.py

# Final evaluation with patient-level CSVs and model parameter counts
python3 scripts/evaluate_final.py
```

### Metrics

Evaluation reports the following metrics at both slice-level and patient-level:
- **Dice coefficient**
- **IoU** (Intersection over Union)
- **Precision**
- **Recall**
- **F1-Score**

Size-stratified results are reported for three lymph node size bins:
- Small: short-axis < 10 mm
- Medium: short-axis 10--15 mm
- Large: short-axis >= 15 mm

## Inference API

FastAPI server for running CST-UNet segmentation on new CT scans.

### Docker (recommended)

```bash
cp .env.example .env
# Edit .env — set absolute paths to model weights and data directory
# Windows users: use forward slashes (C:/Users/...)

docker compose up -d

# Verify
curl http://localhost:8000/api/v1/health
```

### Without Docker

```bash
pip install -r requirements/api.txt

cp .env.example .env
# Edit .env with your paths

bash scripts/run_api.sh
```

### Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/api/v1/health` | No | Health check |
| `POST` | `/api/v1/predict` | `X-API-Key` | Run segmentation on a CT scan |
| `GET` | `/api/v1/model/info` | `X-API-Key` | Model architecture info |

Interactive docs: `http://localhost:8000/docs`

## Project Structure

```
.
├── configs/
│   ├── data/                        # Dataset version configs
│   ├── models/                      # Architecture definitions
│   │   ├── segmentation/            # UNet, UNet++, TransUNet, Swin-UNet, CST-UNet
│   │   └── detection/               # YOLO, DETR
│   └── training/
│       └── segmentation/            # Training hyperparameters per model
│
├── src/
│   ├── api/                         # FastAPI REST server
│   ├── models/                      # Model architectures and registry
│   │   ├── segmentation/            # 5 segmentation models
│   │   └── detection/               # 2 detection models
│   ├── trainers/                    # Model-specific training loops
│   ├── evaluation/                  # Evaluation metrics (Dice, IoU, size-stratified)
│   ├── inference/                   # Prediction and 3D visualization
│   ├── datasets/                    # Dataset classes
│   ├── preprocessing/               # NIFTI processing and slice extraction
│   ├── utils/                       # Transforms, metrics utilities
│   └── validation/                  # Cross-validation and multi-seed
│
├── scripts/
│   ├── train/                       # Per-model training scripts
│   ├── evaluate/                    # Per-model evaluation scripts
│   ├── preprocessing/               # Data preprocessing scripts
│   ├── validation/                  # Cross-validation scripts
│   ├── evaluate_all_experiments.py  # Batch evaluation of all experiments
│   ├── evaluate_final.py           # Final evaluation with CSV export
│   ├── save_predictions.py          # Save 2D/3D prediction visualizations
│   ├── train.sh                     # Unified training entry point
│   └── evaluate.sh                  # Unified evaluation entry point
│
├── docker-compose.yml               # Docker Compose config (reads .env)
├── docker/                          # Dockerfile
├── requirements/                    # Dependency files (base, api, dev)
├── weights/                         # Model weights (pretrained + trained)
├── data/                            # Raw and processed data (gitignored)
├── experiments/                     # Training experiment outputs (gitignored)
└── outputs/                         # Evaluation results (gitignored)
```

## Configuration

Training configs follow this structure (see `configs/training/segmentation/*.yaml`):

```yaml
ver1:
  experiment_name: "model_ver1"
  paths:
    train_annotations: "data/processed/ver1/train_annotations.json"
    val_annotations: "data/processed/ver1/val_annotations.json"
    test_annotations: "data/processed/ver1/test_annotations.json"
    experiments_root: "experiments"
  model:
    # Architecture-specific parameters
  training:
    epochs: 100
    batch_size: 8
    lr: 0.0001
    patience: 15
    seed: 42
  augmentation:
    image_size: 256
    # Augmentation parameters
  evaluation:
    threshold: 0.5
```

