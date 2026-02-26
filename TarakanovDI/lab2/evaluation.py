"""Расчёт метрик качества детектирования: IoU, TPR, FDR."""

from typing import Dict, List, Sequence, Tuple

from dataset import GroundTruthBox
from detector import BoundingBox


# Классы транспортных средств, по которым ведётся оценка
VEHICLE_CLASSES = {"car", "bus", "truck"}


def compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """IoU двух прямоугольников в формате (x1, y1, x2, y2)."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def match_frame(
    gt_boxes: Sequence[GroundTruthBox],
    predictions: Sequence[BoundingBox],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    """Сопоставить предсказания с GT на одном кадре.

    Возвращает ``(tp, fp, fn)`` — только по классам из VEHICLE_CLASSES.
    """
    gt_filtered = [
        b for b in gt_boxes
        if b.class_name.lower() in VEHICLE_CLASSES
    ]
    pred_filtered = sorted(
        (p for p in predictions if p.class_name.lower() in VEHICLE_CLASSES),
        key=lambda p: p.confidence,
        reverse=True,
    )

    if not gt_filtered and not pred_filtered:
        return 0, 0, 0

    gt_matched = [False] * len(gt_filtered)
    tp = 0
    fp = 0

    for pred in pred_filtered:
        best_iou = 0.0
        best_idx = -1

        for i, gt in enumerate(gt_filtered):
            if gt_matched[i]:
                continue
            iou = compute_iou(pred.as_xyxy(), gt.as_xyxy())
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_iou >= iou_threshold and best_idx != -1:
            tp += 1
            gt_matched[best_idx] = True
        else:
            fp += 1

    fn = gt_matched.count(False)
    return tp, fp, fn


class MetricsAccumulator:
    """Накопитель метрик по всему датасету."""

    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0

    def update(
        self,
        gt_boxes: Sequence[GroundTruthBox],
        predictions: Sequence[BoundingBox],
    ) -> Tuple[float, float]:
        """Обновить счётчики по одному кадру.

        Возвращает ``(frame_tpr, frame_fdr)`` для данного кадра.
        """
        tp, fp, fn = match_frame(
            gt_boxes, predictions, self.iou_threshold,
        )
        self.total_tp += tp
        self.total_fp += fp
        self.total_fn += fn

        frame_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        frame_fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        return frame_tpr, frame_fdr

    @property
    def tpr(self) -> float:
        denom = self.total_tp + self.total_fn
        return self.total_tp / denom if denom > 0 else 0.0

    @property
    def fdr(self) -> float:
        denom = self.total_tp + self.total_fp
        return self.total_fp / denom if denom > 0 else 0.0

    def summary(self) -> Dict[str, float]:
        return {
            "TPR": self.tpr,
            "FDR": self.fdr,
            "TP": self.total_tp,
            "FP": self.total_fp,
            "FN": self.total_fn,
        }

    def reset(self) -> None:
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
