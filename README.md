# MultiTaskMRINet 🧠🕵️‍♂️

**A LCNet-050-Based Dual-Task Framework for Joint Brain MRI Authenticity Verification and Tumor Classification with Adversarial Robustness**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📌 Overview

With the rise of sophisticated generative models (GANs) and adversarial attacks (PGD, FGSM), the integrity of medical imaging is under threat. **MultiTaskMRINet** is a lightweight, multi-task convolutional neural network designed to simultaneously detect manipulated brain MRI scans and classify brain tumors. 

Built on an efficient **LCNet-050** backbone, the framework performs two critical clinical tasks in a single forward pass:
1. **Authenticity Verification**: Distinguishes between real and fake MRI scans, identifying GAN-generated deepfakes and adversarially perturbed inputs (PGD, FGSM).
2. **Tumor Classification**: Classifies real scans into four categories: No Tumor, Glioma, Meningioma, and Pituitary.

The framework also integrates an Explainable AI (XAI) module using **Grad-CAM**, offering radiologist-readable spatial explanations for authenticity decisions.

## ✨ Key Features

- **Dual-Task Architecture**: Solves authenticity verification and tumor classification concurrently.
- **Lightweight Backbone**: Utilizes `LCNet-050` from `timm` for efficient inference (under 2M parameters), making it suitable for edge deployment.
- **Adversarial Robustness**: Explicitly trained to detect gradient-based adversarial attacks (FGSM, PGD) and GAN-generated deepfakes.
- **Explainable AI (XAI)**: Includes `Grad-CAM` integration to visualize the regions influencing the model's authenticity predictions.
- **Advanced Training Regimen**: Features a 3-stage curriculum training (warm-up, specialization, and joint fine-tuning), Label Smoothing, MixUp augmentation, and AdamW optimizer with cosine annealing.

## 🏗️ Architecture

```
                    ┌─────────────────────────┐
                    │   LCNet-050 (timm)      │  ← Feature Extractor
                    └──────────┬──────────────┘
                               │  Global Average Pool
                    ┌──────────▼──────────────┐
                    │  Shared Embedding FC     │  (→ 512-d, BN, ReLU, Dropout)
                    └──┬───────────┬──────────┘
                       │           │
            ┌──────────▼──┐  ┌─────▼────────┐
            │ Auth Head   │  │ Tumor Head   │
            │ Real / Fake │  │ 4-way class  │
            └─────────────┘  └──────────────┘
```

## 🚀 Getting Started

### Prerequisites

All dependencies can be found in the notebook setup. Install them via:

```bash
pip install torch torchvision timm albumentations opencv-python scikit-learn seaborn grad-cam
```

### Dataset Structure

The directory root should be structured as follows:

```
data_root/
  ├── real/
  │    ├── notumor/
  │    ├── glioma/
  │    ├── meningioma/
  │    └── pituitary/
  └── fake/
       ├── gan/
       └── attacks/
            ├── fgsm/
            └── pgd/
```

### Running the Code

The entire end-to-end pipeline (Data pre-processing, augmentations, Model definition, 3-Stage Training, and Grad-CAM Evaluation) is unified within the provided Jupyter Notebook (`notebook...ipynb`). 
Simply run the notebook in your environment (local or Kaggle) to begin training the MultiTaskMRINet.

## 📚 Methodology Highlights

- **Data Balancing**: The dataset maintains an 80/20 Real-to-Fake ratio spanning over 10k slices.
- **MRI-Specific Augmentations**: Uses Elastic Transformations, Gamma corrections, contrast enhancements, and noise injections suitable for MRI data.
- **Stratified Patient Split**: Prevents data leakage by effectively grouping patient data based on folder structures during splits.

## 📜 Citation & Research

Based on the research paper: *"MultiTaskMRINet: A LCNet-050-Based Dual-Task Framework for Joint Brain MRI Authenticity Verification and Tumor Classification with Adversarial Robustness"* by Muhammad Rehan Tariq & Abuzar Mehdi.

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
