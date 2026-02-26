"""Загрузка набора кадров и парсинг аннотаций."""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class GroundTruthBox:
    """Одна размеченная рамка из файла аннотаций."""
    frame_id: int
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


class FrameDataset:
    """Набор кадров видео с аннотациями.

    Parameters
    ----------
    images_dir : str
        Путь к директории с .jpg-кадрами (имена вида ``000000.jpg``).
    annotation_path : str
        Путь к текстовому файлу аннотаций.  Каждая строка:
        ``frame_id class_name x_min y_min x_max y_max``.
    """

    FILENAME_TEMPLATE = "{:06d}.jpg"

    def __init__(self, images_dir: str, annotation_path: str):
        self.images_dir = images_dir
        self.annotation_path = annotation_path

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(
                f"Директория с изображениями не найдена: {self.images_dir}"
            )
        if not os.path.isfile(self.annotation_path):
            raise FileNotFoundError(
                f"Файл аннотаций не найден: {self.annotation_path}"
            )

        self._annotations: Dict[int, List[GroundTruthBox]] = {}
        self._parse_annotations()
        self._frame_ids = sorted(self._annotations.keys())

    # ------------------------------------------------------------------
    # Парсинг
    # ------------------------------------------------------------------

    def _parse_annotations(self) -> None:
        with open(self.annotation_path, "r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError(
                        f"Неверный формат (строка {lineno}): «{line}»"
                    )
                frame_id = int(parts[0])
                class_name = parts[1]
                x1, y1, x2, y2 = (int(v) for v in parts[2:6])

                box = GroundTruthBox(
                    frame_id=frame_id,
                    class_name=class_name,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                )
                self._annotations.setdefault(frame_id, []).append(box)

    # ------------------------------------------------------------------
    # Доступ к данным
    # ------------------------------------------------------------------

    @property
    def frame_ids(self) -> List[int]:
        return list(self._frame_ids)

    def __len__(self) -> int:
        return len(self._frame_ids)

    def image_path(self, frame_id: int) -> str:
        return os.path.join(
            self.images_dir, self.FILENAME_TEMPLATE.format(frame_id),
        )

    def load_image(self, frame_id: int) -> np.ndarray:
        path = self.image_path(frame_id)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Не удалось загрузить: {path}")
        return img

    def ground_truth(self, frame_id: int) -> List[GroundTruthBox]:
        return self._annotations.get(frame_id, [])

    def __getitem__(self, idx: int):
        fid = self._frame_ids[idx]
        return fid, self.load_image(fid), self.ground_truth(fid)

    def __iter__(self):
        for fid in self._frame_ids:
            yield fid, self.load_image(fid), self.ground_truth(fid)
