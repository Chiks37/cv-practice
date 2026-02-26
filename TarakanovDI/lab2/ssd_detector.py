"""Детектор на основе SSD MobileNet V2 (TensorFlow frozen graph)."""

from typing import List, Tuple

import cv2
import numpy as np

from detector import BoundingBox, Detector


class SSDMobileNetDetector(Detector):
    """SSD MobileNet V2, обученная на COCO.

    Формат весов — TensorFlow frozen graph (``.pb`` + ``.pbtxt``).
    Файл классов содержит ``__background`` на позиции 0, поэтому
    id класса из сети (1-based) совпадает с индексом в списке.
    """

    def __init__(
        self,
        model_path: str = "models/ssd/frozen_inference_graph.pb",
        config_path: str = "models/ssd/ssd_mobilenet_v2_coco_2018_03_29.pbtxt",
        classes_path: str = "models/ssd/coco_classes.txt",
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        super().__init__(
            model_path=model_path,
            config_path=config_path,
            classes_path=classes_path,
            input_size=(300, 300),
            scale=1.0,
            swap_rb=True,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )

    def _load_network(self) -> cv2.dnn.Net:
        net = cv2.dnn.readNetFromTensorflow(self.model_path, self.config_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            image,
            size=self.input_size,
            swapRB=self.swap_rb,
            crop=False,
        )
        return blob

    def _output_names(self) -> list:
        # TF-модели отдают единственный выход — "detection_out"
        return ["detection_out"]

    def _postprocess(
        self, image: np.ndarray, outputs,
    ) -> List[BoundingBox]:
        h, w = image.shape[:2]
        detections_raw = outputs[0]          # shape (1, 1, N, 7)
        detections_raw = detections_raw[0, 0]

        boxes_xywh: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []

        for row in detections_raw:
            confidence = float(row[2])
            if confidence < self.conf_threshold:
                continue

            class_id = int(row[1])           # 1-based (первая — background)
            if class_id <= 0 or class_id >= len(self.class_names):
                continue

            x1 = int(row[3] * w)
            y1 = int(row[4] * h)
            x2 = int(row[5] * w)
            y2 = int(row[6] * h)

            # clamp
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(confidence)
            class_ids.append(class_id)

        return self._apply_nms(boxes_xywh, scores, class_ids)
