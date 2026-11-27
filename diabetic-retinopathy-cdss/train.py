"""
Main training entry point for Diabetic Retinopathy CDSS.
Trains and fine-tunes EfficientNetB3, ResNet50, and/or DenseNet121,
then runs comparative model evaluation.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_script(script_name: str) -> None:
    """Load a script from notebooks/ by path and execute its main() function."""
    script_path = PROJECT_ROOT / "notebooks" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate DR-CDSS models.")
    parser.add_argument(
        "--model",
        choices=["efficientnet", "resnet", "densenet", "all"],
        default="all",
        help="Which model(s) to train and fine-tune (default: all).",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip running comparative evaluation (06_model_evaluation.py) after training.",
    )
    args = parser.parse_args()

    script_map = {
        "efficientnet": "03_efficientnet_training.py",
        "resnet": "04_resnet_training.py",
        "densenet": "05_densenet_training.py",
    }

    targets = list(script_map.keys()) if args.model == "all" else [args.model]
    for name in targets:
        _run_script(script_map[name])

    if not args.skip_eval:
        _run_script("06_model_evaluation.py")


if __name__ == "__main__":
    main()
