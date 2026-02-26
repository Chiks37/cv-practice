"""CNN classifier: MobileNetV2 with frozen backbone (PyTorch)."""

import logging
import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from classifier import Classifier
from dataset import CLASS_TO_IDX, CLASSES

logger = logging.getLogger(__name__)

# ---- image transforms ------------------------------------------------
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
_SIZE = 224

_train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((_SIZE, _SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

_test_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((_SIZE, _SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


# ---- dataset wrapper --------------------------------------------------
class _ImageDataset(Dataset):
    """Lightweight PyTorch dataset that reads images on-the-fly."""

    def __init__(self, items: List[Tuple[str, str]], transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img)
        return tensor, CLASS_TO_IDX[label]


# ---- classifier -------------------------------------------------------
class CNNClassifier(Classifier):
    """MobileNetV2 with frozen feature extractor.

    Only the classification head is trained, so even on CPU training
    takes just a few minutes for this small dataset.
    """

    def __init__(self, epochs: int = 8, batch_size: int = 16,
                 lr: float = 1e-3):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._device = torch.device("cpu")
        self._model: nn.Module | None = None

    def _build_model(self) -> nn.Module:
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        # freeze all backbone parameters
        for param in backbone.parameters():
            param.requires_grad = False

        # replace classification head
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, len(CLASSES)),
        )
        return backbone.to(self._device)

    # ------------------------------------------------------------------
    def train(self, items: List[Tuple[str, str]]) -> None:
        self._model = self._build_model()
        self._model.train()

        ds = _ImageDataset(items, _train_transform)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True,
                            num_workers=0)

        optimiser = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self._model.parameters()),
            lr=self.lr,
        )
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=2, factor=0.5)

        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            correct = 0
            total = 0

            for images, labels in loader:
                images = images.to(self._device)
                labels = labels.to(self._device)

                optimiser.zero_grad()
                outputs = self._model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimiser.step()

                total_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += images.size(0)

            avg_loss = total_loss / total
            acc = correct / total
            scheduler.step(avg_loss)
            logger.info("CNN epoch %d/%d  loss=%.4f  acc=%.3f",
                        epoch, self.epochs, avg_loss, acc)

        logger.info("CNN: training complete.")

    def predict(self, image_path: str) -> str:
        self._model.eval()
        img = cv2.imread(image_path)
        if img is None:
            return "unknown"
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = _test_transform(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            out = self._model(tensor)
        idx = out.argmax(1).item()
        return CLASSES[idx]

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "cnn_model.pth")
        torch.save(self._model.state_dict(), path)
        logger.info("CNN: model saved to %s", path)

    def load(self, directory: str) -> None:
        self._model = self._build_model()
        path = os.path.join(directory, "cnn_model.pth")
        self._model.load_state_dict(torch.load(path, map_location=self._device))
        self._model.eval()
        logger.info("CNN: model loaded from %s", path)
