# Configuration Files

This directory contains all configuration files for the project.

## Structure

```
configs/
├── models/                    # Model architecture configurations
│   ├── segmentation/          # Segmentation model architectures
│   │   ├── unet.yaml
│   │   ├── unetplusplus.yaml
│   │   ├── transunet.yaml
│   │   ├── swin_unet.yaml
│   │   └── cst_unet.yaml
│   └── detection/             # Detection model architectures
│       ├── yolo.yaml
│       └── detr.yaml
│
├── training/                  # Training configurations (hyperparams, paths)
│   ├── segmentation/          # Segmentation training configs
│   │   ├── unet.yaml          # Contains ver1, ver2 configs
│   │   ├── unetplusplus.yaml
│   │   └── ...
│   └── detection/             # Detection training configs
│
└── data/                      # Data preprocessing configurations
    ├── ver1.yaml
    └── ver2.yaml
```

## Usage

### Model Architecture Config
Defines model structure only:
```yaml
name: unet
architecture:
  encoder_name: "resnet50"
  encoder_weights: "imagenet"
  in_channels: 3
  classes: 1
```

### Training Config
Defines full training setup with paths and hyperparameters.
All paths are relative to the project root.
```yaml
ver1:
  experiment_name: "unet_ver1"
  paths:
    train_annotations: "data/processed/ver1/train_annotations.json"
    val_annotations: "data/processed/ver1/val_annotations.json"
    test_annotations: "data/processed/ver1/test_annotations.json"
    experiments_root: "experiments"
  model:
    encoder_name: "resnet50"
  training:
    epochs: 100
    batch_size: 8
    lr: 0.0001
  augmentation:
    image_size: 256
  evaluation:
    threshold: 0.5
```