"""CLI-приложение для детектирования транспортных средств."""

import argparse
import sys
import time

import cv2

from dataset import FrameDataset
from evaluation import MetricsAccumulator
from ssd_detector import SSDMobileNetDetector
from yolo_detector import YOLODetector
from rcnn_detector import FasterRCNNDetector


# ---------------------------------------------------------------
# Конфигурация доступных моделей
# ---------------------------------------------------------------
MODELS = {
    "ssd": {
        "class": SSDMobileNetDetector,
        "label": "SSD MobileNet V2",
        "kwargs": {
            "model_path": "models/ssd/frozen_inference_graph.pb",
            "config_path": "models/ssd/ssd_mobilenet_v2_coco_2018_03_29.pbtxt",
            "classes_path": "models/ssd/coco_classes.txt",
        },
    },
    "yolo": {
        "class": YOLODetector,
        "label": "YOLOv4-tiny",
        "kwargs": {
            "model_path": "models/yolo/yolov4-tiny.weights",
            "config_path": "models/yolo/yolov4-tiny.cfg",
            "classes_path": "models/yolo/coco.names",
        },
    },
    "rcnn": {
        "class": FasterRCNNDetector,
        "label": "Faster R-CNN ResNet-50",
        "kwargs": {
            "model_path": "models/rcnn/frozen_inference_graph.pb",
            "config_path": "models/rcnn/faster_rcnn_resnet50_coco_2018_01_28.pbtxt",
            "classes_path": "models/ssd/coco_classes.txt",
        },
    },
}


# ---------------------------------------------------------------
# Аргументы командной строки
# ---------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Детектирование транспортных средств на кадрах видео",
    )
    parser.add_argument(
        "--images", required=True,
        help="Путь к директории с изображениями",
    )
    parser.add_argument(
        "--ann", required=True,
        help="Путь к файлу аннотаций (TXT)",
    )
    parser.add_argument(
        "--model", required=True,
        choices=MODELS.keys(),
        help="Модель детектора: ssd | yolo | rcnn",
    )
    parser.add_argument(
        "--conf", type=float, default=0.5,
        help="Порог уверенности (confidence threshold)",
    )
    parser.add_argument(
        "--nms", type=float, default=0.4,
        help="Порог NMS",
    )
    parser.add_argument(
        "--iou", type=float, default=0.5,
        help="IoU-порог для матчинга детекций с GT",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Показывать кадры с детекциями в окне",
    )
    parser.add_argument(
        "--gt", action="store_true",
        help="Рисовать GT-боксы (розовым) при --show",
    )
    parser.add_argument(
        "--step", type=int, default=10,
        help="Обрабатывать каждый N-й кадр (по умолчанию 10)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------
# Отрисовка Ground Truth
# ---------------------------------------------------------------
GT_COLOR = (200, 0, 200)


def draw_gt(image, gt_boxes):
    """Отрисовать GT-боксы пунктирным стилем."""
    vis = image.copy()
    for box in gt_boxes:
        cv2.rectangle(vis, (box.x1, box.y1), (box.x2, box.y2), GT_COLOR, 1)
        label = f"GT: {box.class_name}"
        cv2.putText(
            vis, label,
            (box.x1, box.y2 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, GT_COLOR, 1, cv2.LINE_AA,
        )
    return vis


# ---------------------------------------------------------------
# Наложение метрик на кадр
# ---------------------------------------------------------------
def draw_metrics(image, tpr, fdr, frame_tpr, frame_fdr):
    vis = image.copy()
    lines = [
        f"TPR: {tpr:.3f}",
        f"FDR: {fdr:.3f}",
        f"Frame TPR: {frame_tpr:.3f}",
        f"Frame FDR: {frame_fdr:.3f}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            vis, text,
            (8, 22 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            vis, text,
            (8, 22 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (0, 0, 0), 1, cv2.LINE_AA,
        )
    return vis


# ---------------------------------------------------------------
# Главная логика
# ---------------------------------------------------------------
def main():
    args = parse_args()

    # Загрузка данных
    dataset = FrameDataset(args.images, args.ann)
    print(f"Кадров в датасете: {len(dataset)}")

    # Создание детектора
    model_cfg = MODELS[args.model]
    print(f"Модель: {model_cfg['label']}")
    detector = model_cfg["class"](
        **model_cfg["kwargs"],
        conf_threshold=args.conf,
        nms_threshold=args.nms,
    )

    # Оценка
    accumulator = MetricsAccumulator(iou_threshold=args.iou)
    total_time = 0.0
    processed = 0

    for idx, (frame_id, image, gt_boxes) in enumerate(dataset):
        if idx % args.step != 0:
            continue

        t0 = time.time()
        detections = detector.detect(image)
        dt = time.time() - t0
        total_time += dt
        processed += 1

        frame_tpr, frame_fdr = accumulator.update(gt_boxes, detections)

        if args.show:
            vis = image.copy()
            if args.gt:
                vis = draw_gt(vis, gt_boxes)
            vis = detector.draw(vis, detections)
            vis = draw_metrics(
                vis, accumulator.tpr, accumulator.fdr,
                frame_tpr, frame_fdr,
            )
            cv2.imshow("Detection", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

        if processed % 200 == 0:
            print(
                f"  [{processed}/{len(dataset)}] "
                f"TPR={accumulator.tpr:.3f} FDR={accumulator.fdr:.3f} "
                f"({dt*1000:.0f} ms/frame)"
            )

    if args.show:
        cv2.destroyAllWindows()

    # Итоговый вывод
    s = accumulator.summary()
    avg_ms = (total_time / processed * 1000) if processed else 0
    print()
    print("=" * 50)
    print(f"Модель:            {model_cfg['label']}")
    print(f"Обработано кадров: {processed}")
    print(f"Среднее время:     {avg_ms:.1f} ms/frame")
    print(f"TPR (Recall):      {s['TPR']:.4f}")
    print(f"FDR:               {s['FDR']:.4f}")
    print(f"TP: {s['TP']}  FP: {s['FP']}  FN: {s['FN']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
