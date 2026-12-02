# Uncertainty-Aware Foundation Model Adaptation for Medical Image Segmentation under Structural Absence and Degraded Boundaries

Official PyTorch implementation of **EarlySegModel**, an uncertainty-aware foundation model adaptation framework combining Dirichlet Evidential Deep Learning (EDL) and Speckle-Aware Frequency Calibration (SAFC) for multi-modal medical image segmentation under structural absence and degraded boundaries.

---

## 🌟 Key Features

- **Evidential Query Decoder**: Incorporates Evidential Deep Learning (EDL) into query-based segmentation to model Dirichlet epistemic uncertainty (vacuity) and filter uncertain hallucinations under structural absence.
- **Speckle-Aware Frequency Calibration (SAFC)**: Applies learnable radial soft masks and adaptive low/high-frequency gating over DINOv3 multi-scale representations to suppress ultrasound speckle and preserve degraded boundaries.
- **Multi-Dataset Benchmarking**: Unified support for 5 medical segmentation benchmarks across ultrasound, MRI, and CT modalities (`early_pregnancy`, `acdc`, `tn3k`, `busi`, `synapse`).

---

## 🏗️ Network Architecture

![EarlySegModel Architecture](assets/architecture.png)

---

## 📁 Repository Structure

```text
EarlySegModel/
├── README.md                          # Project overview and quick start guide
├── requirements.txt                   # Python dependencies
├── train.py                           # Multi-dataset training script
├── eval.py                            # Evaluation script (DSC, IoU)
├── assets/
│   └── architecture.png               # Overview & SAFC architecture diagram
├── dinov3/                            # Local DINOv3 backbone implementation
├── models/
│   ├── __init__.py
│   ├── early_seg_model.py             # Main Evidential Query Model & SAFC
│   └── init_weights.py                # Parameter initialization utilities
├── datasets/
│   ├── __init__.py
│   ├── dataset_early_pregnancy.py     # DataLoader 1: Early Pregnancy Ultrasound
│   ├── dataset_acdc.py                # DataLoader 2: ACDC Cardiac MRI
│   ├── dataset_tn3k.py                # DataLoader 3: TN3K Thyroid Ultrasound
│   ├── dataset_busi.py                # DataLoader 4: BUSI Breast Ultrasound
│   └── dataset_synapse.py             # DataLoader 5: Synapse Multi-Organ CT
└── losses/
    ├── __init__.py
    ├── evidential_loss.py             # Dirichlet EDL Loss
    └── mask_matching_loss.py          # Bipartite Hungarian Mask & Class Loss
```

---

## 🛠️ Environment Setup

```bash
conda create -n earlyseg python=3.10 -y
conda activate earlyseg

# Install PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install -r requirements.txt
```

---

## 📊 Dataset Preparation

Organize your dataset directory under `./data/` using standard `train` and `val` subfolder structures:

```text
data/
├── early_pregnancy/
│   ├── images/
│   ├── masks/
│   ├── train_list.txt
│   └── val_list.txt
├── ACDC/
│   ├── train/
│   └── val/
├── TN3K/
│   ├── train/
│   └── val/
├── BUSI/
│   ├── train/
│   └── val/
└── Synapse/
    ├── train/
    └── val/
```

---

## 🚀 Training

To train on the Early Pregnancy Ultrasound dataset:

```bash
python train.py --dataset early_pregnancy --batch_size 4 --epochs 100 --lr 1e-4
```

To train on the ACDC Cardiac MRI dataset:

```bash
python train.py --dataset acdc --batch_size 4 --epochs 100 --lr 1e-4
```

To train on the Synapse Multi-Organ CT dataset:

```bash
python train.py --dataset synapse --batch_size 4 --epochs 100 --lr 1e-4
```

---

## 📈 Evaluation

To evaluate a trained checkpoint:

```bash
python eval.py --dataset early_pregnancy --ckpt_path ./checkpoints/early_pregnancy_best.pth
```

---

## 🙏 Acknowledgement

We gratefully acknowledge [DINOv3](https://github.com/facebookresearch/dinov3) and the open-source medical imaging community for their foundational codebases.
