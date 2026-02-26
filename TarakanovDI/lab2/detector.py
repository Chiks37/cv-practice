"""Базовый абстрактный класс для детекторов объектов."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class BoundingBox:
    """Результат детектирования одного объекта."""
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def as_xywh(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1


class Detector(ABC):
    """Абстрактный детектор объектов на базе OpenCV DNN."""

    def __init__(
        self,
        model_path: str,
        config_path: str,
        classes_path: str,
        input_size: Tuple[int, int] = (300, 300),
        scale: float = 1.0,
        swap_rb: bool = True,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        self.model_path = model_path
        self.config_path = config_path
        self.input_size = input_size
        self.scale = scale
        self.swap_rb = swap_rb
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        self.class_names = self._read_classes(classes_path)
        self.net = self._load_network()
        self._colors: dict = {}

    @abstractmethod
    def _load_network(self) -> cv2.dnn.Net:
        """Загрузить сеть (readNetFromTensorflow / readNetFromDarknet и т.п.)."""
        ...

    @abstractmethod
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Подготовить blob из изображения."""
        ...

    @abstractmethod
    def _postprocess(
        self, image: np.ndarray, outputs
    ) -> List[BoundingBox]:
        """Распарсить выход сети в список BoundingBox."""
        ...

    # ------------------------------------------------------------------
    # Общие методы
    # ------------------------------------------------------------------

    @staticmethod
    def _read_classes(path: str) -> List[str]:
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def detect(self, image: np.ndarray) -> List[BoundingBox]:
        """Полный пайплайн: preprocess → forward → postprocess."""
        blob = self._preprocess(image)
        self.net.setInput(blob)
        outputs = self.net.forward(self._output_names())
        return self._postprocess(image, outputs)

    def _output_names(self) -> list:
        """Имена выходных слоёв (по умолчанию — все unconnected)."""
        return self.net.getUnconnectedOutLayersNames()

    def _apply_nms(
        self,
        boxes_xywh: List[List[int]],
        scores: List[float],
        class_ids: List[int],
    ) -> List[BoundingBox]:
        """NMS по классам → список BoundingBox."""
        if not boxes_xywh:
            return []

        result: List[BoundingBox] = []
        for cls in set(class_ids):
            idxs = [i for i, c in enumerate(class_ids) if c == cls]
            cls_boxes = [boxes_xywh[i] for i in idxs]
            cls_scores = [scores[i] for i in idxs]

            kept = cv2.dnn.NMSBoxes(
                cls_boxes, cls_scores,
                self.conf_threshold, self.nms_threshold,
            )
            if len(kept) == 0:
                continue

            for k in np.array(kept).flatten():
                i = idxs[k]
                x, y, w, h = boxes_xywh[i]
                name = (
                    self.class_names[class_ids[i]]
                    if 0 <= class_ids[i] < len(self.class_names)
                    else str(class_ids[i])
                )
                result.append(BoundingBox(
                    class_id=class_ids[i],
                    class_name=name,
                    confidence=scores[i],
                    x1=x, y1=y,
                    x2=x + w, y2=y + h,
                ))
        return result

    # ------------------------------------------------------------------
    # Визуализация
    # ------------------------------------------------------------------

    def _color_for(self, class_id: int) -> Tuple[int, int, int]:
        if class_id not in self._colors:
            rng = np.random.RandomState(class_id * 17 + 5)
            self._colors[class_id] = tuple(int(c) for c in rng.randint(60, 255, 3))
        return self._colors[class_id]

    def draw(
        self, image: np.ndarray, detections: List[BoundingBox],
    ) -> np.ndarray:
        """Отрисовать bounding-box-ы на копии изображения."""
        vis = image.copy()
        for det in detections:
            color = self._color_for(det.class_id)
            cv2.rectangle(vis, (det.x1, det.y1), (det.x2, det.y2), color, 2)

            label = f"{det.class_name} {det.confidence:.3f}"
            (tw, th), base = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1,
            )
            # подпись под верхней границей bbox
            label_y = det.y1 + th + base + 4
            cv2.rectangle(
                vis,
                (det.x1, det.y1),
                (det.x1 + tw + 4, label_y + 2),
                color, -1,
            )
            cv2.putText(
                vis, label,
                (det.x1 + 2, det.y1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
        return vis
