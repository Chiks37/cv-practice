# Практическая работа №2. Детектирование объектов на изображениях с использованием библиотеки OpenCV

## Описание

Приложение для детектирования транспортных средств (автомобили, автобусы) на последовательности кадров видео с использованием модуля DNN библиотеки OpenCV. Реализована поддержка трёх моделей нейронных сетей с единым интерфейсом.

## Структура проекта

```
lab2/
├── detector.py        — базовый абстрактный класс Detector, dataclass BoundingBox
├── ssd_detector.py    — детектор SSD MobileNet V2
├── yolo_detector.py   — детектор YOLOv4-tiny
├── rcnn_detector.py   — детектор Faster R-CNN ResNet-50
├── dataset.py         — загрузка кадров и парсинг аннотаций
├── evaluation.py      — расчёт метрик IoU, TPR, FDR
├── main.py            — CLI-приложение
├── requirements.txt   — зависимости
└── README.md
```

## Установка и запуск

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

```bash
python main.py --images data --ann data/mov03478.txt --model yolo
```

### Параметры

| Параметр | Описание | По умолчанию |
|----------|----------|-------------|
| `--images` | Путь к директории с изображениями | (обязательный) |
| `--ann` | Путь к файлу аннотаций | (обязательный) |
| `--model` | Модель: `ssd`, `yolo`, `rcnn` | (обязательный) |
| `--conf` | Порог уверенности | 0.5 |
| `--nms` | Порог NMS | 0.4 |
| `--iou` | IoU-порог для матчинга | 0.5 |
| `--show` | Показывать кадры в окне | выкл. |
| `--gt` | Рисовать GT-боксы | выкл. |
| `--step` | Обрабатывать каждый N-й кадр | 10 |

---

## Описание моделей

### 1. SSD MobileNet V2

**Источник:** [TensorFlow Model Zoo](http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz)

#### Предобработка

Входное изображение преобразуется в blob размером $300 \times 300$ пикселей с перестановкой каналов BGR → RGB:

$$\text{blob} = \texttt{blobFromImage}(I,\; \text{size}=(300, 300),\; \text{swapRB}=\text{True})$$

#### Постобработка

Модель возвращает тензор формы $(1, 1, N, 7)$, где каждая строка содержит:
$$[\_, \text{class\_id}, \text{confidence}, x_{\min}, y_{\min}, x_{\max}, y_{\max}]$$

Координаты нормализованы в диапазоне $[0, 1]$ и масштабируются к размерам исходного изображения:

$$x_{\text{px}} = x_{\text{norm}} \cdot W, \quad y_{\text{px}} = y_{\text{norm}} \cdot H$$

Идентификатор класса начинается с 1 (позиция 0 — `__background`). Далее выполняется фильтрация по порогу уверенности и NMS по каждому классу отдельно.

---

### 2. YOLOv4-tiny

**Источник:** [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)

#### Предобработка

Входное изображение нормализуется и преобразуется в blob размером $416 \times 416$:

$$\text{blob} = \texttt{blobFromImage}\left(I,\; \frac{1}{255},\; (416, 416),\; \text{swapRB}=\text{True}\right)$$

#### Постобработка

Сеть возвращает выходы с нескольких масштабных уровней. Каждая детекция содержит:
- координаты центра и размеры: $(c_x, c_y, w, h)$ в нормализованном виде;
- вероятности для каждого из 80 классов COCO.

Выбор класса:
$$\hat{c} = \arg\max_k p_k, \quad p = \max_k p_k$$

Преобразование координат из формата «центр + размер» в «углы»:
$$x_1 = c_x \cdot W - \frac{w \cdot W}{2}, \quad y_1 = c_y \cdot H - \frac{h \cdot H}{2}$$
$$x_2 = c_x \cdot W + \frac{w \cdot W}{2}, \quad y_2 = c_y \cdot H + \frac{h \cdot H}{2}$$

После фильтрации по порогу уверенности применяется NMS отдельно для каждого класса.

---

### 3. Faster R-CNN ResNet-50

**Источник:** [TensorFlow Model Zoo](http://download.tensorflow.org/models/object_detection/faster_rcnn_resnet50_coco_2018_01_28.tar.gz)

#### Предобработка

Аналогично SSD: blob размером $300 \times 300$ с перестановкой каналов.

$$\text{blob} = \texttt{blobFromImage}(I,\; \text{size}=(300, 300),\; \text{swapRB}=\text{True})$$

#### Постобработка

Архитектура Faster R-CNN состоит из двух этапов:
1. **RPN (Region Proposal Network)** — генерирует предложения регионов (2 класса: фон/объект).
2. **Классификатор** — уточняет класс и координаты каждого региона (90 классов COCO).

Используется выход второго этапа (`detection_out_final`). Формат выхода аналогичен SSD: $(1, 1, N, 7)$ с нормализованными координатами. Идентификаторы классов 0-based, поэтому к ним прибавляется 1 для согласования с файлом классов, содержащим `__background` на позиции 0.

---

## Метрики качества

### IoU (Intersection over Union)

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}$$

Детекция считается верной (TP), если $\text{IoU} \geq 0.5$ и класс совпадает.

### TPR (True Positive Rate / Recall)

$$\text{TPR} = \frac{TP}{TP + FN}$$

Доля реальных объектов, корректно обнаруженных моделью.

### FDR (False Discovery Rate)

$$\text{FDR} = \frac{FP}{TP + FP}$$

Доля ложных срабатываний среди всех детекций.

### Алгоритм матчинга

1. Предсказания сортируются по убыванию уверенности.
2. Для каждого предсказания ищется GT-бокс с наибольшим IoU.
3. Если $\text{IoU} \geq 0.5$ и GT-бокс ещё не сопоставлен — засчитывается TP.
4. Иначе — FP. Непокрытые GT-боксы — FN.

### NMS (Non-Maximum Suppression)

Для устранения дублирующихся рамок:
- Детекции сортируются по уверенности.
- Если $\text{IoU}(d_i, d_j) > \tau_{\text{NMS}}$, менее уверенная детекция удаляется.

---

## Результаты

| Модель | TPR | FDR | TP | FP | FN | Время/кадр |
|--------|-----|-----|----|----|----|-----------:|
| SSD MobileNet V2 | 0.5052 | 0.0144 | 1028 | 15 | 1007 | 71 мс |
| **YOLOv4-tiny** | **0.8973** | 0.0829 | 1826 | 165 | 209 | 80 мс |
| Faster R-CNN ResNet-50 | 0.8398 | 0.1159 | 1709 | 224 | 326 | 2195 мс |

**Лучшая модель по TPR:** YOLOv4-tiny (0.897) при сопоставимой скорости с SSD и значительно быстрее R-CNN.

---

## Иерархия классов

```
Detector (ABC)              — базовый абстрактный класс
├── SSDMobileNetDetector    — SSD MobileNet V2
├── YOLODetector            — YOLOv4-tiny
└── FasterRCNNDetector      — Faster R-CNN ResNet-50

FrameDataset                — загрузка кадров и аннотаций
MetricsAccumulator          — накопление и расчёт TPR/FDR
```
