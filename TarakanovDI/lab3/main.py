"""CLI application for image classification of Nizhny Novgorod landmarks.

Usage examples
--------------
Train & test BoW::

    python main.py --data data --split data/train.txt --method bow --mode both

Train & test CNN::

    python main.py --data data --split data/train.txt --method cnn --mode both

Test only (load saved model)::

    python main.py --data data --split data/train.txt --method bow --mode test
"""

import argparse
import logging
import sys
from typing import List, Tuple

from dataset import load_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Default directories for saved models
_MODEL_DIRS = {
    "bow": "models/bow",
    "cnn": "models/cnn",
}


def _create_classifier(method: str, args: argparse.Namespace):
    """Factory: return the right Classifier subclass."""
    if method == "bow":
        from bow_classifier import BoWClassifier
        return BoWClassifier(n_clusters=args.clusters)
    elif method == "cnn":
        from cnn_classifier import CNNClassifier
        return CNNClassifier(epochs=args.epochs,
                             batch_size=args.batch_size,
                             lr=args.lr)
    else:
        raise ValueError(f"Unknown method: {method}")


def _evaluate(clf, items: List[Tuple[str, str]], step: int = 1):
    """Predict on *items* (with optional step) and print metrics."""
    sampled = items[::step]
    correct = 0
    total = 0
    per_class: dict[str, dict[str, int]] = {}

    for path, gt in sampled:
        pred = clf.predict(path)
        total += 1
        if pred == gt:
            correct += 1

        # confusion bookkeeping
        if gt not in per_class:
            per_class[gt] = {"tp": 0, "fp": 0, "fn": 0}
        if pred not in per_class:
            per_class[pred] = {"tp": 0, "fp": 0, "fn": 0}

        if pred == gt:
            per_class[gt]["tp"] += 1
        else:
            per_class[gt]["fn"] += 1
            per_class[pred]["fp"] += 1

    accuracy = correct / total if total else 0.0
    logger.info("Accuracy: %.2f %%  (%d / %d, step=%d)",
                accuracy * 100, correct, total, step)

    for cls in sorted(per_class):
        s = per_class[cls]
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        logger.info("  %-20s  prec=%.3f  rec=%.3f  F1=%.3f", cls, prec, rec, f1)

    return accuracy


def main():
    ap = argparse.ArgumentParser(
        description="Classification of Nizhny Novgorod landmarks")
    ap.add_argument("--data", required=True,
                    help="Root directory with NNSUDataset/ and ExtDataset/")
    ap.add_argument("--split", required=True,
                    help="Path to train.txt split file")
    ap.add_argument("--method", choices=["bow", "cnn"], required=True,
                    help="Algorithm: bow or cnn")
    ap.add_argument("--mode", choices=["train", "test", "both"],
                    default="both",
                    help="Mode of operation (default: both)")
    ap.add_argument("--step", type=int, default=1,
                    help="Evaluate every N-th test image (default: 1)")

    # BoW params
    ap.add_argument("--clusters", type=int, default=100,
                    help="Number of visual words for BoW (default: 100)")

    # CNN params
    ap.add_argument("--epochs", type=int, default=8,
                    help="Training epochs for CNN (default: 8)")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="Batch size for CNN (default: 16)")
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Learning rate for CNN (default: 1e-3)")

    args = ap.parse_args()

    # ---- load data ----
    train_items, test_items = load_split(args.data, args.split)
    logger.info("Loaded %d train, %d test images.", len(train_items),
                len(test_items))

    clf = _create_classifier(args.method, args)
    model_dir = _MODEL_DIRS[args.method]

    # ---- train ----
    if args.mode in ("train", "both"):
        clf.train(train_items)
        clf.save(model_dir)

    # ---- test ----
    if args.mode in ("test", "both"):
        if args.mode == "test":
            clf.load(model_dir)
        accuracy = _evaluate(clf, test_items, step=args.step)
        print(f"\n{'='*40}")
        print(f"  Method : {args.method.upper()}")
        print(f"  Accuracy : {accuracy*100:.2f} %")
        print(f"{'='*40}\n")


if __name__ == "__main__":
    main()
