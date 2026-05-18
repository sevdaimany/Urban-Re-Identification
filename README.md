# Enhancing Urban Object Re-Identification with Part-Aware Transformers and Semantic-Guided Retrieval

Official implementation and experiments for our ICIP 2025 Urban Object Re-Identification challenge work.

## Overview

Urban Object Re-Identification (ReID) focuses on matching the same urban object instance across different viewpoints, lighting conditions, seasons, and recording sessions.

Unlike person or vehicle ReID, urban ReID introduces additional challenges:

* heavy compression artifacts,
* low-resolution imagery,
* strong viewpoint variation,
* seasonal/environmental changes,
* high intra-class similarity,
* and limited labeled data.

This project adapts the **Part-Aware Transformer (PAT)** architecture to the urban domain and explores multiple enhancements for improving robustness and retrieval performance.

Our work achieved:

* **3rd Place** in the IEEE ICIP 2025 Urban Object Re-Identification Challenge
* strong performance across multiple ablation experiments
* improved retrieval robustness under noisy real-world conditions

---

## Main Contributions

### 1. Part-Aware Transformer Adaptation

We adapted the PAT architecture, originally designed for person ReID, to urban object re-identification.

The model leverages:

* global and local transformer features,
* part-guided self-distillation,
* and similarity-aware representation learning.

---

### 2. Classification-Guided Retrieval

We introduced semantic filtering using a pretrained ResNet classifier.

Two strategies were explored:

* **Hard classification**

  * restrict retrieval candidates to the same predicted semantic class

* **Soft classification**

  * integrate class probabilities into distance calculations

Hard semantic filtering produced the best overall retrieval performance.

---

### 3. Autoencoder-Based Feature Fusion

We trained an unsupervised autoencoder and fused latent embeddings with transformer features.

This aimed to:

* enrich representations,
* capture structural image information,
* and improve robustness under visual variability.

---

### 4. Super-Resolution Experiments

We evaluated SwinIR-based super-resolution preprocessing to investigate whether enhanced image quality improves urban ReID performance.

Findings:

* SR preprocessing improved some fine details,
* but sometimes distorted discriminative features,
* making naive SR-only training ineffective.

Mixed LR+SR training nearly matched the best baseline performance after careful learning-rate tuning.

---

## Datasets

### Challenge Dataset

A proprietary challenge dataset collected over multiple months containing:

* waste containers,
* trash bins,
* crossroads,
* and other urban objects.

The dataset includes:

* seasonal variation,
* viewpoint shifts,
* lighting/weather changes,
* and partial occlusions.

### UrbAM-ReID

We additionally used the public UrbAM-ReID dataset for external evaluation and robustness analysis.

Paper:
Moral et al. — *Long-Term Urban Object Re-Identification*

---

## Results

### Best Performing Configuration

| Method                    | Kaggle Score |
| ------------------------- | ------------ |
| Baseline PAT              | 0.21749      |
| Random Patch Augmentation | 0.24673      |
| RPT + Color Jitter        | **0.26910**  |

### Classification-Guided Retrieval

| Method              | mAP        |
| ------------------- | ---------- |
| Baseline            | 0.4288     |
| Soft Classification | 0.4204     |
| Hard Classification | **0.4365** |

### Super-Resolution Experiments

| Setup   | Score       |
| ------- | ----------- |
| LR-only | **0.26910** |
| SR-only | 0.22252     |
| LR + SR | 0.26850     |

---

## Key Insights

Some important findings from this work:

* aggressive optimization can lead to strong overfitting despite excellent validation metrics,
* preserving original image characteristics can outperform naive super-resolution,
* semantic consistency improves retrieval quality,
* and robustness-focused augmentations matter more than blindly increasing model complexity.

---

## Tech Stack

* PyTorch
* OpenCV
* Vision Transformers
* PAT (Part-Aware Transformer)
* SwinIR
* ResNet
* NumPy / Pandas / Scikit-learn

---

## Repository Structure

```bash
├── models/
├── training/
├── evaluation/
├── augmentation/
├── autoencoder/
├── super_resolution/
├── notebooks/
├── results/
└── README.md
```

---

## Example Pipeline

```text
Input Image
    ↓
Urban Object Detection / Cropping
    ↓
PAT Feature Extraction
    ↓
Optional Semantic Classification
    ↓
Embedding Retrieval
    ↓
Ranking + Re-Identification
```

---

## Research Focus

This project focused heavily on:

* robustness under real-world conditions,
* representation quality,
* retrieval consistency,
* failure analysis,
* and practical generalization rather than benchmark-only optimization.

---

## Citation

If you use this repository or build upon this work, please cite:

```bibtex
@article{urbanreid2025,
  title={Enhancing Urban Object Re-Identification with Part-Aware Transformers and Semantic-Guided Retrieval},
  author={Imany, Sevda and Abdelhamid, Alaa Yasser Mahmoud},
  year={2025}
}
```

---

## Author

Sevda Imany & Alaa Yasser

