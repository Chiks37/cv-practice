"""Bag-of-Words classifier: SIFT + KMeans + SVM."""

import logging
import os
from typing import List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from classifier import Classifier
from dataset import load_image

logger = logging.getLogger(__name__)


class BoWClassifier(Classifier):
    """Bag of Visual Words with SIFT descriptors.

    Pipeline:
        1. Extract SIFT descriptors from each image (up to *max_keypoints*).
        2. Cluster all descriptors with MiniBatchKMeans.
        3. Build a normalised histogram per image.
        4. Scale features with StandardScaler.
        5. Train a LinearSVC.
    """

    def __init__(self, n_clusters: int = 100, max_keypoints: int = 1000):
        self.n_clusters = n_clusters
        self.max_keypoints = max_keypoints
        self._sift = cv2.SIFT_create(nfeatures=max_keypoints)
        self._kmeans: MiniBatchKMeans | None = None
        self._scaler: StandardScaler | None = None
        self._clf: LinearSVC | None = None

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _extract_descriptors(self, img: np.ndarray) -> np.ndarray | None:
        """Return SIFT descriptors (N×128) or *None*."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, des = self._sift.detectAndCompute(gray, None)
        return des

    def _build_histogram(self, des: np.ndarray) -> np.ndarray:
        """Assign each descriptor to nearest cluster and build a
        normalised histogram."""
        labels = self._kmeans.predict(des)
        hist, _ = np.histogram(labels, bins=range(self.n_clusters + 1))
        hist = hist.astype(np.float64)
        s = hist.sum()
        if s > 0:
            hist /= s
        return hist

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def train(self, items: List[Tuple[str, str]]) -> None:
        logger.info("BoW: extracting SIFT descriptors from %d images …",
                    len(items))

        all_des: list[np.ndarray] = []
        valid: list[tuple[int, str]] = []     # (index into all_des, label)
        per_image_des: list[np.ndarray] = []

        for path, label in items:
            img = load_image(path)
            des = self._extract_descriptors(img)
            if des is not None:
                per_image_des.append(des)
                valid.append((len(per_image_des) - 1, label))
                all_des.append(des)

        stacked = np.vstack(all_des)
        logger.info("BoW: clustering %d descriptors into %d words …",
                     stacked.shape[0], self.n_clusters)

        self._kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            batch_size=1024,
            n_init=3,
        )
        self._kmeans.fit(stacked)

        # build histograms
        logger.info("BoW: building histograms …")
        X = np.array([self._build_histogram(per_image_des[i])
                       for i, _ in valid])
        y = np.array([label for _, label in valid])

        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X)

        logger.info("BoW: training LinearSVC …")
        self._clf = LinearSVC(class_weight="balanced",
                              max_iter=5000,
                              random_state=42)
        self._clf.fit(X, y)
        logger.info("BoW: training complete.")

    def predict(self, image_path: str) -> str:
        img = load_image(image_path)
        des = self._extract_descriptors(img)
        if des is None:
            return "unknown"
        hist = self._build_histogram(des).reshape(1, -1)
        hist = self._scaler.transform(hist)
        return self._clf.predict(hist)[0]

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        joblib.dump({
            "kmeans": self._kmeans,
            "scaler": self._scaler,
            "clf": self._clf,
            "n_clusters": self.n_clusters,
        }, os.path.join(directory, "bow_model.pkl"))
        logger.info("BoW: model saved to %s", directory)

    def load(self, directory: str) -> None:
        data = joblib.load(os.path.join(directory, "bow_model.pkl"))
        self._kmeans = data["kmeans"]
        self._scaler = data["scaler"]
        self._clf = data["clf"]
        self.n_clusters = data["n_clusters"]
        logger.info("BoW: model loaded from %s", directory)
