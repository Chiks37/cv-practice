"""Abstract base classifier."""

from abc import ABC, abstractmethod
from typing import List, Tuple


class Classifier(ABC):
    """Common interface for BoW and CNN classifiers."""

    @abstractmethod
    def train(self, items: List[Tuple[str, str]]) -> None:
        """Train the classifier on ``[(image_path, label), ...]``."""

    @abstractmethod
    def predict(self, image_path: str) -> str:
        """Return predicted class label for a single image."""

    @abstractmethod
    def save(self, directory: str) -> None:
        """Persist model artefacts to *directory*."""

    @abstractmethod
    def load(self, directory: str) -> None:
        """Restore model artefacts from *directory*."""
