"""
Generate Diabetic Retinopathy predictions for unlabeled images in dataset/raw/Test_images/
matching dataset/raw/test.csv, and save results to reports/test_predictions.csv.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf

import src.classification.loss_functions  # noqa: F401 - register custom losses
from src.preprocessing.augmentation import DRAugmentor
from src.utils.config import BATCH_SIZE, DATASET_DIR, DR_CLASSES, IMAGE_SIZE, MODELS_DIR, REPORTS_DIR


def _resolve_image_path(test_dir: Path, id_code: str) -> str | None:
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        p = test_dir / f"{id_code}{ext}"
        if p.is_file():
            return str(p)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict DR grades on dataset/raw/Test_images/.")
    parser.add_argument(
        "--model",
        choices=["efficientnet", "resnet", "densenet"],
        default="efficientnet",
        help="Model checkpoint to use (default: efficientnet).",
    )
    args = parser.parse_args()

    model_map = {
        "efficientnet": (
            Path(MODELS_DIR) / "efficientnet_b3_best.keras",
            DRAugmentor(rescale=None),
        ),
        "resnet": (
            Path(MODELS_DIR) / "resnet50_best.keras",
            DRAugmentor(rescale=None, preprocessing_function=tf.keras.applications.resnet50.preprocess_input),
        ),
        "densenet": (
            Path(MODELS_DIR) / "densenet121_best.keras",
            DRAugmentor(rescale=None, preprocessing_function=tf.keras.applications.densenet.preprocess_input),
        ),
    }

    model_path, augmentor = model_map[args.model]
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    test_csv = DATASET_DIR / "raw" / "test.csv"
    test_dir = DATASET_DIR / "raw" / "Test_images"
    if not test_dir.is_dir():
        test_dir = DATASET_DIR / "raw" / "test_images"

    df = pd.read_csv(test_csv)
    df["image_path"] = df["id_code"].apply(lambda x: _resolve_image_path(test_dir, str(x)))
    df_existing = df.dropna(subset=["image_path"]).copy()

    print(f"Found {len(df_existing)} / {len(df)} test images on disk in {test_dir}.")
    if df_existing.empty:
        print("No test images found on disk.")
        return

    gen = augmentor.val_datagen.flow_from_dataframe(
        dataframe=df_existing,
        x_col="image_path",
        y_col=None,
        target_size=IMAGE_SIZE,
        batch_size=min(BATCH_SIZE, len(df_existing)),
        class_mode=None,
        shuffle=False,
    )

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(str(model_path), compile=False)
    probs = model.predict(gen, verbose=1)

    pred_grades = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    out_df = pd.DataFrame({
        "id_code": df_existing["id_code"].values,
        "diagnosis": pred_grades,
        "diagnosis_label": [DR_CLASSES.get(int(g), f"Grade {g}") for g in pred_grades],
        "confidence": np.round(confidences, 4),
        "referable_dr": pred_grades >= 2,
    })

    out_path = Path(REPORTS_DIR) / "test_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\nSaved {len(out_df)} predictions to {out_path}")
    print("\nPredicted Grade Distribution:")
    print(out_df["diagnosis_label"].value_counts().to_string())


if __name__ == "__main__":
    main()
