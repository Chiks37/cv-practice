"""Dataset utilities for loading images and train/test splits."""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

CLASS_MAP = {
    "01_NizhnyNovgorodKremlin": "kremlin",
    "04_ArkhangelskCathedral": "cathedral",
    "08_PalaceOfLabor": "palace",
}

CLASSES = sorted(CLASS_MAP.values())          # cathedral, kremlin, palace
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _label_from_path(rel: str) -> str:
    """Extract class label from a relative path like
    ``NNSUDataset/01_NizhnyNovgorodKremlin/img.jpg``."""
    for part in Path(rel).parts:
        if part in CLASS_MAP:
            return CLASS_MAP[part]
    raise ValueError(f"Cannot determine class for path: {rel}")


def load_split(data_root: str,
               train_txt: str) -> Tuple[List[Tuple[str, str]],
                                        List[Tuple[str, str]]]:
    """Return ``(train_items, test_items)`` where each item is
    ``(absolute_path, label_str)``.

    *train.txt* uses Windows backslashes — we normalise them here.
    Test set = all images minus train set.
    """
    root = Path(data_root)

    # ---- read train list (Windows-style backslashes) ----
    train_rels: set[str] = set()
    with open(train_txt, encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip().replace("\\", "/")
            if rel:
                train_rels.add(rel)

    # ---- collect every image under data_root ----
    all_rels: set[str] = set()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            all_rels.add(str(p.relative_to(root)))

    test_rels = sorted(all_rels - train_rels)

    train_items = [(str(root / r), _label_from_path(r))
                   for r in sorted(train_rels) if _has_class(r)]
    test_items = [(str(root / r), _label_from_path(r))
                  for r in test_rels if _has_class(r)]

    return train_items, test_items


def _has_class(rel: str) -> bool:
    """Check that the path belongs to one of the known class dirs."""
    return any(part in CLASS_MAP for part in Path(rel).parts)


def load_image(path: str, size: Tuple[int, int] | None = None) -> np.ndarray:
    """Read image via OpenCV (BGR). Optionally resize."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if size is not None:
        img = cv2.resize(img, size)
    return img
