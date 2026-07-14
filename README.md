# Cross-Slice Transformer with Adaptive Slice Fusion for Lymph Node Segmentation in CT Imaging

Official source code for the paper
**"Cross-Slice Transformer with Adaptive Slice Fusion for Lymph Node Segmentation in CT Imaging."**

This repository contains everything needed to reproduce the paper: the preprocessing pipeline, the
Cross-Slice Transformer (CST) model and all baselines, the training and evaluation scripts, and the
cross-validation splits used for every reported number.

---

## Overview

Lymph node segmentation in CT is hard: nodes are small, low-contrast, and easily confused with
neighbouring vessels and soft tissue. Fully-3D networks are heavy and data-hungry, while plain 2D
models ignore the volumetric continuity that radiologists rely on.

We propose a **2.5D Cross-Slice Transformer (CST) U-Net**. The model takes a short stack of adjacent
axial slices, encodes each one with a **shared 2D encoder**, and uses a lightweight **transformer
across the slices** to learn — per case — how much each neighbouring slice should contribute to the
prediction for the centre slice (*adaptive slice fusion*). This captures 3D context while keeping the
model small (~8M parameters) and running at native in-plane resolution.

```
Input: a stack of CT slices (centre ± neighbours) + 1 anatomy-prior channel
        │
        ▼
  Shared 2D encoder        →  per-slice feature maps
  Cross-Slice Transformer  →  per-slice importance weights  (adaptive fusion)
  Weighted fusion          →  fused centre-slice features
  U-Net decoder            →  segmentation mask for the centre slice
```

Two ideas make this work on lymph nodes specifically:

- **Anatomy prior.** Organ masks from [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
  (heart, aorta, trachea, oesophagus, SVC, IVC, pulmonary artery, and the five lung lobes) are dilated
  into a broad anatomical "corridor" where mediastinal nodes can plausibly occur, and fed as an extra
  input channel.
- **Corridor crop.** Each volume is cropped to a fixed window centred on this corridor, so the network
  always sees the relevant anatomy at full resolution.

The CST is compared against **nnU-Net**, **U-Net (ResNet-50)**, **TransUNet**, and **SwinUNet** under
identical preprocessing, augmentation, loss, and training schedule, so any difference reflects the
architecture alone.

![Qualitative comparison of lymph node segmentations](assets/qualitative_comparison.png)

*Qualitative 3D comparison on validation cases. Green is the ground-truth lymph node mask, red is each
model's prediction (overlap appears olive). The per-case Dice is shown above each volume.*

---

## Installation

```bash
git clone https://github.com/bcaitu/CT_detection_segmentation.git
cd CT_detection_segmentation

python -m venv venv && source venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Only needed if you run preprocessing from raw scans
pip install TotalSegmentator
```

A CUDA-capable GPU is required for training and evaluation.

---

## Data

The study uses two publicly available CT lymph node collections from
[The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/):

- **CT Lymph Nodes** — mediastinal (`MED_LYMPH_*`) and abdominal (`ABD_LYMPH_*`) cases.
- **Mediastinal-Lymph-Node-SEG** — additional segmented mediastinal cases (`case_*`).

Only **fully annotated** patients are used; partially annotated scans are excluded from all
experiments. After download, the NIfTI files should be arranged as:

```
data/raw/nifti/CT Lymph Nodes/              # ABD_LYMPH_*  +  MED_LYMPH_*
data/raw/nifti/Mediastinal-Lymph-Node-SEG/  # case_*
```

Two dataset versions are reported, both using the **same** CST recipe and the **same** anatomy prior,
differing only in anatomical region and corridor crop:

- **ver2** — mediastinal only, 256×256 corridor (spine-anchored). Main dataset for the headline results.
- **ver1** — full body (thoracic + abdominal, includes `ABD_LYMPH_*`), 384×384 corridor (aorta-anchored).

> If you already have the preprocessed `data/processed/` arrays from the release, skip preprocessing
> and go straight to **Training**.

---

## 1. Preprocessing

Run the full pipeline with a single command. It writes everything under `data/processed/`:

```bash
# ver2 — mediastinal corridor, 256 px (default)
bash scripts/preprocess.sh

# ver1 — full body, 384 px (adds the abdominal ABD_LYMPH cases)
bash scripts/preprocess.sh --dataset ver1
```

The pipeline runs six steps in order: (1) TotalSegmentator organ masks, (2) volume-of-interest
extraction and resampling to 1.5 × 0.5 × 0.5 mm, (3) the anatomy-prior mask, (4) corridor crop,
(5) signed-distance-transform prior, and (6) the 5-fold cross-validation splits. The final splits are
written to `data/processed/<dataset>_new/cv_splits_<dataset>/`.

If a run is interrupted, resume from any step:

```bash
bash scripts/preprocess.sh --step 4            # ver2, restart at the corridor crop
bash scripts/preprocess.sh --dataset ver1 --step 4
```

---

## 2. Training

`scripts/train.py` is the single entry point for every model. Choose the **model** and the **dataset**:

```bash
# CST (ours)
python scripts/train.py --model cst --dataset ver2 --fold 0 --gpus 0

# Baselines — same command, just change --model
python scripts/train.py --model unet      --dataset ver2 --fold 0 --gpus 0
python scripts/train.py --model transunet --dataset ver2 --fold 0 --gpus 0
python scripts/train.py --model swinunet  --dataset ver2 --fold 0 --gpus 0
```

Train on the full-body dataset by passing `--dataset ver1`. To run the full cross-validation, repeat
each command for `--fold 0` through `--fold 4`. Use `--exp-version <name>` to label and group runs.

Each run writes to `results/<model>/<exp_version>/fold_<n>/`, containing the resolved `config.yaml`,
a per-epoch `metrics.csv`, TensorBoard event files, and `stage1_best.pth` (the best EMA checkpoint
used for evaluation). View the curves with:

```bash
tensorboard --logdir results
```

---

## 3. Evaluation

Evaluate any checkpoint with the canonical metric — **mean per-patient Dice** over the full corridor
volume (no test-time augmentation, no post-processing):

```bash
python scripts/evaluate.py \
  --checkpoint results/cst/v1/fold_0/stage1_best.pth \
  --splits-dir data/processed/ver2_new/cv_splits_ver2/fold_0 \
  --device cuda:0
```

This prints the mean Dice, precision, recall, and the number of validation patients for that fold.

---

## 4. Quick sanity check

Confirm the environment, data, and pipeline work end-to-end with a short 2-epoch run:

```bash
bash scripts/smoke_test.sh
```

---

## Repository structure

```
src/
  models/        cst.py, unet.py, swinunet.py, transunet.py
  data/          dataset.py        — 2.5D patch dataloader
  losses/        combined.py       — the segmentation loss
  training/      trainer.py        — training / validation / inference primitives
  evaluation/    metrics.py, eval_*.py, viz_*.py
  preprocessing/ 01..06            — the preprocessing pipeline

scripts/
  preprocess.sh  run the full preprocessing pipeline
  train.py       train any model (--model, --dataset, --fold)
  evaluate.py    evaluate a checkpoint
  smoke_test.sh  2-epoch sanity check of the whole pipeline

configs/
  training/      cst.yaml, baselines.yaml
  ablation/      one-change-each variants (extends cst.yaml)
  preprocessing/ ver1.yaml, ver2.yaml
  splits/        committed CV fold assignments

data/            raw and preprocessed data (not tracked in git)
results/         training outputs, per run (not tracked in git)
```

---

## Notes

- **Reproducibility.** Cross-validation fold assignments are fixed in `configs/splits/` and reused
  across every model, so all models are trained and tested on exactly the same patients. The anatomy
  prior used for all reported results is the broad prior (7 mediastinal structures + lung lobes,
  dilated 15 mm); the same prior is used for training and validation.
- **Metric.** All reported numbers are mean per-patient Dice, averaged across patients with equal
  weight; empty-vs-empty cases count as Dice = 1.

---

## Citation

If you use this code, the models, or the preprocessing pipeline in your research, please cite the
paper:

> B. Abdikenov, Z. Kairat, T. Zhaksylyk, Y. Orazayev, B. Ayanbayev and N. Saidnassim,
> "Cross-Slice Transformer With Adaptive Slice Fusion for Lymph Node Segmentation in CT Imaging,"
> *IEEE Access*, vol. 14, pp. 98650–98666, 2026, doi: 10.1109/ACCESS.2026.3707636.

```bibtex
@article{abdikenov2026cst,
  author  = {Abdikenov, B. and Kairat, Z. and Zhaksylyk, T. and Orazayev, Y. and
             Ayanbayev, B. and Saidnassim, N.},
  title   = {Cross-Slice Transformer With Adaptive Slice Fusion for Lymph Node
             Segmentation in {CT} Imaging},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {98650--98666},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3707636}
}
```

### Data sources

The CT scans come from two public collections in
[The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/). Please also cite the
original data and TCIA:

```bibtex
@inproceedings{roth2014lymph,
  author    = {Roth, Holger R. and Lu, Le and Seff, Ari and Cherry, Kevin M. and
               Hoffman, Joanne and Wang, Shijun and Liu, Jiamin and Turkbey, Evrim and
               Summers, Ronald M.},
  title     = {A New 2.5{D} Representation for Lymph Node Detection Using Random Sets of
               Deep Convolutional Neural Network Observations},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  year      = {2014},
  doi       = {10.1007/978-3-319-10404-1_65}
}

@article{clark2013tcia,
  author  = {Clark, Kenneth and Vendt, Bruce and Smith, Kirk and others},
  title   = {The Cancer Imaging Archive ({TCIA}): Maintaining and Operating a Public
             Information Repository},
  journal = {Journal of Digital Imaging},
  volume  = {26},
  number  = {6},
  pages   = {1045--1057},
  year    = {2013},
  doi     = {10.1007/s10278-013-9622-7}
}
```

### Methods and tools this work builds on

The pipeline and baselines rely on the following; please cite them where relevant:

```bibtex
@article{wasserthal2023totalsegmentator,
  author  = {Wasserthal, Jakob and Breit, Hanns-Christian and Meyer, Manfred T. and others},
  title   = {{TotalSegmentator}: Robust Segmentation of 104 Anatomic Structures in {CT} Images},
  journal = {Radiology: Artificial Intelligence},
  volume  = {5},
  number  = {5},
  year    = {2023},
  doi     = {10.1148/ryai.230024}
}

@article{isensee2021nnunet,
  author  = {Isensee, Fabian and Jaeger, Paul F. and Kohl, Simon A. A. and
             Petersen, Jens and Maier-Hein, Klaus H.},
  title   = {{nnU-Net}: A Self-Configuring Method for Deep Learning-Based Biomedical
             Image Segmentation},
  journal = {Nature Methods},
  volume  = {18},
  number  = {2},
  pages   = {203--211},
  year    = {2021},
  doi     = {10.1038/s41592-020-01008-z}
}

@inproceedings{ronneberger2015unet,
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  title     = {{U-Net}: Convolutional Networks for Biomedical Image Segmentation},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  pages     = {234--241},
  year      = {2015},
  doi       = {10.1007/978-3-319-24574-4_28}
}

@article{chen2021transunet,
  author  = {Chen, Jieneng and Lu, Yongyi and Yu, Qihang and Luo, Xiangde and
             Adeli, Ehsan and Wang, Yan and Lu, Le and Yuille, Alan L. and Zhou, Yuyin},
  title   = {{TransUNet}: Transformers Make Strong Encoders for Medical Image Segmentation},
  journal = {arXiv preprint arXiv:2102.04306},
  year    = {2021}
}

@inproceedings{cao2022swinunet,
  author    = {Cao, Hu and Wang, Yueyue and Chen, Joy and Jiang, Dongsheng and
               Zhang, Xiaopeng and Tian, Qi and Wang, Manning},
  title     = {{Swin-Unet}: Unet-Like Pure Transformer for Medical Image Segmentation},
  booktitle = {European Conference on Computer Vision (ECCV) Workshops},
  year      = {2022}
}

@misc{iakubovskii2019smp,
  author       = {Iakubovskii, Pavel},
  title        = {Segmentation Models Pytorch},
  year         = {2019},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/qubvel/segmentation_models.pytorch}}
}

@inproceedings{ghiasi2021copypaste,
  author    = {Ghiasi, Golnaz and Cui, Yin and Srinivas, Aravind and Qian, Rui and
               Lin, Tsung-Yi and Cubuk, Ekin D. and Le, Quoc V. and Zoph, Barret},
  title     = {Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2021}
}

@inproceedings{salehi2017tversky,
  author    = {Salehi, Seyed Sadegh Mohseni and Erdogmus, Deniz and Gholipour, Ali},
  title     = {Tversky Loss Function for Image Segmentation Using {3D} Fully Convolutional
               Deep Networks},
  booktitle = {Machine Learning in Medical Imaging (MLMI)},
  year      = {2017},
  doi       = {10.1007/978-3-319-67389-9_44}
}

@inproceedings{lin2017focal,
  author    = {Lin, Tsung-Yi and Goyal, Priya and Girshick, Ross and He, Kaiming and
               Doll{\'a}r, Piotr},
  title     = {Focal Loss for Dense Object Detection},
  booktitle = {IEEE International Conference on Computer Vision (ICCV)},
  year      = {2017},
  doi       = {10.1109/ICCV.2017.324}
}

@inproceedings{kervadec2019boundary,
  author    = {Kervadec, Hoel and Bouchtiba, Jihene and Desrosiers, Christian and
               Granger, {\'E}ric and Dolz, Jose and Ben Ayed, Ismail},
  title     = {Boundary Loss for Highly Unbalanced Segmentation},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2019}
}

@inproceedings{loshchilov2019adamw,
  author    = {Loshchilov, Ilya and Hutter, Frank},
  title     = {Decoupled Weight Decay Regularization},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}
```
