"""Детектор на основе YOLOv4-tiny (Darknet)."""

from typing import List, Tuple

import cv2
import numpy as np

from detector import BoundingBox, Detector


class YOLODetector(Detector):
    """YOLOv4-tiny, обученная на COCO.

    Формат весов — Darknet (``.weights`` + ``.cfg``).
    Файл классов (``coco.names``) не содержит ``__background``,
    поэтому индексация 0-based.
    """

    def __init__(
        self,
        model_path: str = "models/yolo/yolov4-tiny.weights",
        config_path: str = "models/yolo/yolov4-tiny.cfg",
        classes_path: str = "models/yolo/coco.names",
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        super().__init__(
            model_path=model_path,
            config_path=config_path,
            classes_path=classes_path,
            input_size=(416, 416),
            scale=1.0 / 255.0,
            swap_rb=True,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )

    def _load_network(self) -> cv2.dnn.Net:
        net = cv2.dnn.readNetFromDarknet(self.config_path, self.model_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=self.scale,
            size=self.input_size,
            swapRB=self.swap_rb,
            crop=False,
        )
        return blob

    def _postprocess(
        self, image: np.ndarray, outputs,
    ) -> List[BoundingBox]:
        h, w = image.shape[:2]

        boxes_xywh: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []

        for layer_out in outputs:
            for detection in layer_out:
                class_scores = detection[5:]
                class_id = int(np.argmax(class_scores))
                confidence = float(class_scores[class_id])

                if confidence < self.conf_threshold:
                    continue

                cx = detection[0] * w
                cy = detection[1] * h
                bw = detection[2] * w
                bh = detection[3] * h

                x1 = int(cx - bw / 2)
                y1 = int(cy - bh / 2)
                box_w = int(bw)
                box_h = int(bh)

                # clamp
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                box_w = min(box_w, w - x1)
                box_h = min(box_h, h - y1)
                if box_w <= 0 or box_h <= 0:
                    continue

                boxes_xywh.append([x1, y1, box_w, box_h])
                scores.append(confidence)
                class_ids.append(class_id)

        return self._apply_nms(boxes_xywh, scores, class_ids)
