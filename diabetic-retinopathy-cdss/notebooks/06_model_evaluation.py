"""
06 - Multi-Model Evaluation and Comparative Analysis Script.
Compares EfficientNetB3, ResNet50, and DenseNet121 across clinical metrics:
  - Quadratic Weighted Kappa (QWK)
  - Accuracy, Sensitivity, Specificity, Precision, F1-score
  - Referable DR screening performance (Grades 0-1 vs Grades 2-4)
  - Multi-class ROC curves and confusion matrices
Generates publication-quality charts and reports.
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.metrics import calculate_clinical_metrics
import src.classification.loss_functions  # noqa: F401 - register custom losses
from src.preprocessing.augmentation import DRAugmentor
from src.utils.config import (
    BATCH_SIZE,
    CSV_PATH,
    DATASET_DIR,
    DR_CLASSES,
    IMAGE_SIZE,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.utils.database import DRDatabase
from src.utils.dataset_loader import DRDatasetLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(levelname)-7s │ %(message)s")
logger = logging.getLogger("dr_cdss.eval")


def generate_comparison_summary(results_dict: dict, save_dir: Path):
    """Generate comparative figures and tables across all models."""
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparison Table
    rows = []
    for model_name, m in results_dict.items():
        rows.append({
            "Model Architecture": model_name,
            "Accuracy": f"{m['accuracy'] * 100:.2f}%",
            "QWK": f"{m['quadratic_weighted_kappa']:.4f}",
            "Macro F1": f"{m['f1_macro']:.4f}",
            "Sensitivity (Recall)": f"{m['recall_sensitivity_macro'] * 100:.2f}%",
            "Specificity": f"{m['specificity_macro'] * 100:.2f}%",
            "Referable DR Sens": f"{m['referable_dr_screening']['sensitivity'] * 100:.2f}%",
            "Referable DR Spec": f"{m['referable_dr_screening']['specificity'] * 100:.2f}%",
            "Referable DR AUC": f"{m['referable_dr_screening']['roc_auc']:.4f}",
        })

    df_comp = pd.DataFrame(rows)

    # Save Markdown Table
    table_md_path = save_dir / "model_comparison_table.md"
    df_comp.to_markdown(str(table_md_path), index=False)
    logger.info("Saved comparison markdown to %s", table_md_path)

    # 2. Comparative Bar Chart
    models = list(results_dict.keys())
    qwk_scores = [results_dict[m]["quadratic_weighted_kappa"] for m in models]
    acc_scores = [results_dict[m]["accuracy"] for m in models]
    ref_sens = [results_dict[m]["referable_dr_screening"]["sensitivity"] for m in models]
    ref_spec = [results_dict[m]["referable_dr_screening"]["specificity"] for m in models]

    x = np.arange(len(models))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - 1.5 * width, acc_scores, width, label="Accuracy", color="#1f77b4")
    ax.bar(x - 0.5 * width, qwk_scores, width, label="QWK", color="#2ca02c")
    ax.bar(x + 0.5 * width, ref_sens, width, label="Referable Sensitivity", color="#d62728")
    ax.bar(x + 1.5 * width, ref_spec, width, label="Referable Specificity", color="#ff7f0e")

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Comparative Evaluation: EfficientNetB3 vs. ResNet50 vs. DenseNet121", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylim([0, 1.1])
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = save_dir / "model_comparison_barchart.png"
    plt.savefig(str(chart_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved comparison bar chart to %s", chart_path)

    return df_comp


def evaluate_saved_models() -> dict:
    """Load saved .keras checkpoints and evaluate them on the test split."""
    import tensorflow as tf

    loader = DRDatasetLoader(data_dir=DATASET_DIR / "raw" / "train_images", csv_path=CSV_PATH)
    _, _, test_df = loader.create_splits(test_size=0.15, val_size=0.15, random_state=42)
    test_df = test_df.copy()
    test_df["diagnosis_str"] = test_df["diagnosis"].astype(str)

    classes = [str(i) for i in range(len(DR_CLASSES))]
    class_names = [DR_CLASSES.get(i, f"Grade {i}") for i in range(len(DR_CLASSES))]
    y_true = test_df["diagnosis"].values

    model_specs = [
        ("EfficientNetB3 (Primary)", Path(MODELS_DIR) / "efficientnet_b3_best.keras", DRAugmentor(rescale=None)),
        (
            "ResNet50 (Baseline)",
            Path(MODELS_DIR) / "resnet50_best.keras",
            DRAugmentor(rescale=None, preprocessing_function=tf.keras.applications.resnet50.preprocess_input),
        ),
        (
            "DenseNet121 (Comparison)",
            Path(MODELS_DIR) / "densenet121_best.keras",
            DRAugmentor(rescale=None, preprocessing_function=tf.keras.applications.densenet.preprocess_input),
        ),
    ]

    results = {}
    for label, model_path, augmentor in model_specs:
        if not model_path.is_file():
            logger.warning("Checkpoint not found: %s (skipping)", model_path)
            continue
        test_gen = augmentor.create_val_generator(
            test_df,
            x_col="image_path",
            y_col="diagnosis_str",
            classes=classes,
            target_size=IMAGE_SIZE,
            batch_size=min(BATCH_SIZE, len(test_df)),
            class_mode="categorical",
            shuffle=False,
        )
        logger.info("Evaluating %s from %s on %d test samples...", label, model_path, len(test_df))
        model = tf.keras.models.load_model(str(model_path), compile=False)
        preds = model.predict(test_gen, verbose=0)
        results[label] = calculate_clinical_metrics(y_true, preds, class_names=class_names)

    return results


def main():
    print("=" * 65)
    print("  PHASE 5: MULTI-MODEL COMPARATIVE EVALUATION")
    print("=" * 65)

    save_dir = Path(REPORTS_DIR) / "figures"
    db = DRDatabase()
    metadata_records = db.get_model_metadata()

    print(f"Loaded {len(metadata_records)} model performance records from SQLite database.")

    results = evaluate_saved_models()
    if not results:
        print("No trained model checkpoints found in models/. Train models first.")
        return

    df_comp = generate_comparison_summary(results, save_dir)
    print("\n" + "=" * 65)
    print("  MODEL COMPARISON SUMMARY TABLE")
    print("=" * 65)
    print(df_comp.to_string(index=False))
    print("=" * 65)
    print(f"\nArtifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
