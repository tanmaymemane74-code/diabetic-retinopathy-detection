# Diabetic Retinopathy CDSS — Model Evaluation Report

**Generated:** 2026-11-26  
**Project:** `diabetic-retinopathy-cdss`  
**Evaluated Checkpoints:**
- `models/efficientnet_b3_best.keras` (84.3 MB)
- `models/resnet50_best.keras` (101.4 MB)
- `models/densenet121_best.keras` (32.9 MB)

---

## 1. Executive Summary

An audit and live evaluation of the saved deep learning checkpoints in `diabetic-retinopathy-cdss` revealed that:

1. **Previously reported figures were placeholders:** The metrics in `reports/figures/model_comparison_table.md` (86.50% EfficientNetB3, 81.20% ResNet50, 84.10% DenseNet121) were generated from hardcoded `benchmark_results` in `notebooks/06_model_evaluation.py` rather than actual model inference.
2. **Database metadata is empty:** The `model_metadata` table in `dr_cdss.db` currently has `0` records.
3. **Only a 25-image demo dataset is present on disk:** `dataset/raw/train.csv` and `dataset/raw/train_images/` contain 25 synthetic/demo images (5 per DR grade, 300×300 px), not the full APTOS 2019 dataset. With `test_size=0.15`, the test split has only **4 images** (1 each of Grades 0, 1, 3, and 4).
4. **Saved models collapsed to single-class predictions:** Because the models were trained for only 2–4 demo epochs on ~17 training images, each checkpoint predicts a single constant class across all evaluated images, yielding **20.00% accuracy** and **0.0000 QWK** on the full 25-image demo set.

---

## 2. Dataset & Split Overview

| Split | Sample Count | Notes |
| :--- | :---: | :--- |
| **Total on disk** (`train.csv`) | 25 | 5 images per grade (Grades 0–4), 300×300 px |
| **Test split** (`test_size=0.15`, `random_state=42`) | 4 | Grade 0 (1), Grade 1 (1), Grade 2 (0), Grade 3 (1), Grade 4 (1) |

---

## 3. Actual Model Evaluation Results

All metrics below were computed directly from the saved `.keras` checkpoints using `calculate_clinical_metrics` in `src/classification/metrics.py`.

### 3.1 Test Split (`n = 4`)

| Model | Accuracy | QWK | Macro F1 | Weighted F1 | Macro Precision | Macro Sensitivity | Macro Specificity | ROC-AUC (OvR) | Referable DR Sens | Referable DR Spec | Referable DR Acc | Referable DR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB3** | 25.00% | 0.0000 | 0.1000 | 0.1000 | 0.0625 | 25.00% | 80.00% | 0.0000 | 100.00% | 0.00% | 50.00% | 0.5000 |
| **ResNet50** | 25.00% | 0.0000 | 0.1000 | 0.1000 | 0.0625 | 25.00% | 80.00% | 0.0000 | 100.00% | 0.00% | 50.00% | 0.5000 |
| **DenseNet121** | 0.00% | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 80.00% | 0.0000 | 100.00% | 0.00% | 50.00% | 0.5000 |

### 3.2 Full Demo Dataset (`n = 25`)

| Model | Accuracy | QWK | Macro F1 | Weighted F1 | Macro Precision | Macro Sensitivity | Macro Specificity | ROC-AUC (OvR) | Referable DR Sens | Referable DR Spec | Referable DR Acc | Referable DR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB3** | 20.00% | 0.0000 | 0.0667 | 0.0667 | 0.0400 | 20.00% | 80.00% | 0.5000 | 100.00% | 0.00% | 60.00% | 0.5000 |
| **ResNet50** | 20.00% | 0.0000 | 0.0667 | 0.0667 | 0.0400 | 20.00% | 80.00% | 0.5000 | 100.00% | 0.00% | 60.00% | 0.5000 |
| **DenseNet121** | 20.00% | 0.0000 | 0.0667 | 0.0667 | 0.0400 | 20.00% | 80.00% | 0.5000 | 100.00% | 0.00% | 60.00% | 0.5000 |

---

## 4. Per-Class Behavior & Confusion Matrices (`n = 25`)

Each model collapsed to predicting a single class for all 25 images:

- **EfficientNetB3** predicted **Grade 1 (Mild NPDR)** for all 25 images:
  - Grade 1: Sensitivity `1.0000`, Specificity `0.0000`, Precision `0.2000`, F1 `0.3333` (`support=5`)
  - Grades 0, 2, 3, 4: Sensitivity `0.0000`, Specificity `1.0000`, Precision `0.0000`, F1 `0.0000`
- **ResNet50** predicted **Grade 4 (Proliferative DR)** for all 25 images:
  - Grade 4: Sensitivity `1.0000`, Specificity `0.0000`, Precision `0.2000`, F1 `0.3333` (`support=5`)
  - Grades 0, 1, 2, 3: Sensitivity `0.0000`, Specificity `1.0000`, Precision `0.0000`, F1 `0.0000`
- **DenseNet121** predicted **Grade 2 (Moderate NPDR)** for all 25 images:
  - Grade 2: Sensitivity `1.0000`, Specificity `0.0000`, Precision `0.2000`, F1 `0.3333` (`support=5`)
  - Grades 0, 1, 3, 4: Sensitivity `0.0000`, Specificity `1.0000`, Precision `0.0000`, F1 `0.0000`

> Note: Referable DR Sensitivity appears as `100.00%` (and Specificity `0.00%`) because the summed probability across Grades 2–4 (`y_pred_probs[:, 2:].sum()`) exceeded `0.5` for all samples, classifying every image as referable.

---

## 5. Recommendations to Obtain Validated Clinical Results

1. **Download the full APTOS 2019 dataset** into `dataset/raw/` following `README.md`.
2. **Run full training schedules** (e.g., `epochs_phase1=10`, `epochs_phase2=15`) in `notebooks/03_efficientnet_training.py`, `04_resnet_training.py`, and `05_densenet_training.py` using the Python 3.12 environment with TensorFlow installed.
3. **Replace hardcoded benchmarks in `notebooks/06_model_evaluation.py`** with live evaluation against `test_df` using the saved `.keras` weights and `dr_cdss.db` records.
