import cv2
import numpy as np


def display_opencv_window(image_array):
    """
    Отображает изображение в окне OpenCV и ожидает нажатия клавиши.

    Args:
        image_array (np.ndarray): Массив изображения BGR для отображения

    Returns:
        int: Код возврата (всегда 0)
    """
    window_name_str = 'image'
    cv2.imshow(window_name_str, image_array)
    cv2.waitKey(0)
    cv2.destroyAllWindows() 
    return 0
    

def resize_image_nearest(image_array, target_width_int, target_height_int):
    """
    Изменяет размер изображения с использованием интерполяции по ближайшему соседу.

    Args:
        image_array (np.ndarray): Исходное изображение
        target_width_int (int): Желаемая ширина
        target_height_int (int): Желаемая высота

    Returns:
        np.ndarray: Измененное изображение
    """
    source_height_int, source_width_int, num_channels_int = image_array.shape

    # Вычисляем индексы пикселей исходного изображения для каждого пикселя целевого
    x_indices_array = (np.linspace(0, source_width_int - 1, target_width_int)).astype(int)
    y_indices_array = (np.linspace(0, source_height_int - 1, target_height_int)).astype(int)

    # Создаем сетки индексов
    y_grid_array, x_grid_array = np.meshgrid(y_indices_array, x_indices_array, indexing='ij')

    # Извлекаем пиксели по индексам с правильным порядком индексации
    resized_image_array = image_array[y_grid_array, x_grid_array, :]
    return resized_image_array.astype(np.uint8)


def apply_sepia_effect(image_array):
    """
    Применяет эффект сепии к изображению.

    Args:
        image_array (np.ndarray): Исходное изображение BGR

    Returns:
        np.ndarray: Изображение с эффектом сепии
    """
    image_float_array = image_array.astype(np.float32)

    # Извлекаем цветовые каналы
    red_channel_array = image_float_array[:, :, 2]
    green_channel_array = image_float_array[:, :, 1]
    blue_channel_array = image_float_array[:, :, 0]

    # Матрица преобразования сепии
    sepia_red_channel = 0.393 * red_channel_array + 0.769 * green_channel_array + 0.189 * blue_channel_array
    sepia_green_channel = 0.349 * red_channel_array + 0.686 * green_channel_array + 0.168 * blue_channel_array
    sepia_blue_channel = 0.272 * red_channel_array + 0.534 * green_channel_array + 0.131 * blue_channel_array

    # Собираем результат в формате BGR (синий, зеленый, красный)
    sepia_image_array = np.stack([sepia_blue_channel, sepia_green_channel, sepia_red_channel], axis=2)
    return np.clip(sepia_image_array, 0, 255).astype(np.uint8)


def apply_vignette_effect(image_array):
    """
    Применяет эффект виньетки (затемнение по краям).

    Args:
        image_array (np.ndarray): Исходное изображение

    Returns:
        np.ndarray: Изображение с эффектом виньетки
    """
    image_height_int, image_width_int, _ = image_array.shape

    # Создаем координатные сетки
    y_coords_array, x_coords_array = np.ogrid[:image_height_int, :image_width_int]

    # Центр изображения и максимальная диагональ
    center_x_float = image_width_int / 2
    center_y_float = image_height_int / 2
    max_diagonal_float = np.sqrt(center_x_float**2 + center_y_float**2)

    # Вычисляем расстояние от центра для каждого пикселя
    distance_from_center_array = np.sqrt(
        (x_coords_array - center_x_float)**2 + (y_coords_array - center_y_float)**2
    )

    # Коэффициент затемнения (центр = 1, края = 0)
    shading_coefficient_array = 1 - (distance_from_center_array / max_diagonal_float)**2
    shading_coefficient_array = np.clip(shading_coefficient_array, 0, 1)

    # Применяем коэффициент ко всем каналам
    vignetted_image_array = image_array * shading_coefficient_array[..., np.newaxis]
    return vignetted_image_array.astype(np.uint8)


def select_region_points(image_array):
    """
    Взаимодействует с пользователем для выбора двух точек с помощью мыши.

    Args:
        image_array (np.ndarray): Изображение для выбора точек

    Returns:
        list: Список из двух кортежей (x, y)
    """
    selected_points_list = []

    def on_mouse_click(event, x_coord_int, y_coord_int, flags, param):
        """Обработчик клика мыши."""
        if event == cv2.EVENT_LBUTTONDOWN:
            selected_points_list.append((x_coord_int, y_coord_int))

    window_title_str = 'image'
    cv2.imshow(window_title_str, image_array)
    cv2.setMouseCallback(window_title_str, on_mouse_click)

    # Ждем пока пользователь выберет две точки
    while len(selected_points_list) < 2:
        cv2.waitKey(1)

    cv2.destroyAllWindows()
    return selected_points_list


def pixelate_region(image_array, region_points_list):
    """
    Применяет пикселизацию к прямоугольной области, заданной двумя точками.

    Args:
        image_array (np.ndarray): Исходное изображение
        region_points_list (list): Список из двух кортежей (x, y) - углов области

    Returns:
        np.ndarray: Изображение с пикселизированной областью
    """
    image_height_int, image_width_int, _ = image_array.shape
    pixel_block_size_int = 20

    # Сортируем координаты для получения правильных границ
    x_left_int, x_right_int = sorted([region_points_list[0][0], region_points_list[1][0]])
    y_top_int, y_bottom_int = sorted([region_points_list[0][1], region_points_list[1][1]])

    processed_image_array = image_array.copy()
    region_of_interest_array = processed_image_array[y_top_int:y_bottom_int, x_left_int:x_right_int]

    roi_height_int, roi_width_int, _ = region_of_interest_array.shape

    # Вычисляем размеры сетки блоков
    num_blocks_y_int = roi_height_int // pixel_block_size_int
    num_blocks_x_int = roi_width_int // pixel_block_size_int

    # Обрезаем ROI до кратности размеру блока
    trimmed_roi_array = region_of_interest_array[:num_blocks_y_int * pixel_block_size_int, :num_blocks_x_int * pixel_block_size_int]

    # Усредняем каждый блок
    averaged_pixels_array = trimmed_roi_array.reshape(
        num_blocks_y_int, pixel_block_size_int, num_blocks_x_int, pixel_block_size_int, 3
    ).mean(axis=(1, 3), dtype=int)

    # Размножаем усредненные значения до размера блока
    pixelated_roi_array = np.repeat(
        np.repeat(averaged_pixels_array, pixel_block_size_int, axis=0), pixel_block_size_int, axis=1
    )

    # Вставляем обработанную область обратно в изображение
    processed_image_array[y_top_int:y_top_int + pixelated_roi_array.shape[0],
                          x_left_int:x_left_int + pixelated_roi_array.shape[1]] = pixelated_roi_array

    return processed_image_array


def add_rectangle_frame(image_array, border_thickness_int):
    """
    Добавляет прямоугольную одноцветную рамку к изображению.

    Args:
        image_array (np.ndarray): Исходное изображение
        border_thickness_int (int): Толщина рамки в пикселях

    Returns:
        np.ndarray: Изображение с рамкой
    """
    image_height_int, image_width_int, _ = image_array.shape
    framed_image_array = image_array.copy()
    frame_color_array = np.array([120, 50, 200], dtype=np.uint8)

    # Применяем цвет к краям изображения
    framed_image_array[:, :border_thickness_int] = frame_color_array
    framed_image_array[:, image_width_int - border_thickness_int:] = frame_color_array
    framed_image_array[:border_thickness_int, :] = frame_color_array
    framed_image_array[image_height_int - border_thickness_int:, :] = frame_color_array

    return framed_image_array


def apply_decorative_frame(image_array, frame_index_int):
    """
    Накладывает фигурную рамку из PNG файла с поддержкой альфа-канала.

    Args:
        image_array (np.ndarray): Исходное изображение
        frame_index_int (int): Индекс рамки (0, 1 или 2)

    Returns:
        np.ndarray: Изображение с фигурной рамкой
    """
    image_height_int, image_width_int, _ = image_array.shape
    frame_files_list = [
        "service_images/Frame1.png",
        "service_images/Frame2.png",
        "service_images/Frame3.png"
    ]

    # Проверка границ индекса
    if frame_index_int >= len(frame_files_list):
        print(f"Ошибка: индекс рамки {frame_index_int} вне диапазона! Доступно: {len(frame_files_list)}")
        return image_array
    
    # Загружаем рамку с альфа-каналом
    frame_image_array = cv2.imread(frame_files_list[frame_index_int], cv2.IMREAD_UNCHANGED)

    if frame_image_array is None:
        print(f"Ошибка: файл {frame_files_list[frame_index_int]} не найден!")
        return image_array

    # Обработка без альфа-канала (3 канала - BGR)
    num_frame_channels_int = frame_image_array.shape[2]
    if num_frame_channels_int == 3:
        resized_frame_image_array = resize_image_nearest(
            frame_image_array, image_width_int, image_height_int
        )
        is_not_white_mask = ~(resized_frame_image_array == [255, 255, 255]).all(axis=2)
        image_array[is_not_white_mask] = resized_frame_image_array[is_not_white_mask]
        return image_array

    # Обработка с альфа-каналом (4 канала - BGRA)
    resized_frame_image_array = resize_image_nearest(
        frame_image_array, image_width_int, image_height_int
        )

    # Извлекаем альфа-канал и нормализуем
    alpha_opacity_array = resized_frame_image_array[:, :, 3].astype(np.float32) / 255.0

    # Получаем BGR компоненты рамки
    frame_bgr_channels_array = resized_frame_image_array[:, :, :3].astype(np.float32)

    # Конвертируем исходное изображение в float для смешивания
    input_float_image_array = image_array.astype(np.float32)

    # Применяем alpha blending
    alpha_3channel_array = alpha_opacity_array[:, :, np.newaxis]
    blended_image_array = (
        input_float_image_array * (1 - alpha_3channel_array) +
        frame_bgr_channels_array * alpha_3channel_array
    )

    return np.clip(blended_image_array, 0, 255).astype(np.uint8)


def add_lens_flares(image_array):
    """
    Добавляет эффект бликов объектива к изображению.
    Args:
        image_array (np.ndarray): Исходное изображение

    Returns:
        np.ndarray: Изображение с эффектом бликов
    """
    image_height_int, image_width_int, _ = image_array.shape
    flare_file_path_str = "service_images/light.png"

    flare_image_array = cv2.imread(flare_file_path_str, cv2.IMREAD_UNCHANGED)

    if flare_image_array is None:
        print(f"Ошибка: файл {flare_file_path_str} не найден!")
        return image_array
    # Масштабируем блик до четверти размера изображения
    target_flare_height_int = image_height_int // 2
    target_flare_width_int = image_width_int // 2
    resized_flare_image_array = resize_image_nearest(
        flare_image_array, target_flare_width_int, target_flare_height_int
    )
    # Обработка с альфа-каналом
    num_flare_channels_int = resized_flare_image_array.shape[2]
    if num_flare_channels_int == 4:
        alpha_opacity_array = (resized_flare_image_array[:, :, 3].astype(np.float32) / 255.0)
        flare_bgr_channels_array = resized_flare_image_array[:, :, :3].astype(np.float32)

        # Получаем верхний левый квадрант изображения
        img_region_array = image_array[:target_flare_height_int, :target_flare_width_int].astype(np.float32)

        # Смешиваем с учетом альфа
        alpha_3channel_array = alpha_opacity_array[:, :, np.newaxis]
        flare_intensity_float = 0.8
        mixed_region_array = (
            img_region_array * (1 - alpha_3channel_array * flare_intensity_float) +
            flare_bgr_channels_array * alpha_3channel_array * flare_intensity_float
        )

        image_array[:target_flare_height_int, :target_flare_width_int] = np.clip(mixed_region_array, 0, 255).astype(np.uint8)
    else:
        # Обработка без альфа-канала (старый метод)
        is_not_white_mask = ~(resized_flare_image_array == [255, 255, 255]).all(axis=2)
        overlay_image_array = (
            0.8 * resized_flare_image_array + 0.2 * image_array[:target_flare_height_int, :target_flare_width_int]
        ).astype(np.uint8)
        image_array[:target_flare_height_int, :target_flare_width_int][is_not_white_mask] = overlay_image_array[is_not_white_mask]

    return image_array


def apply_watercolor_texture(image_array):
    """
    Наложение текстуры акварельной бумаги на изображение.

    Args:
        image_array (np.ndarray): Исходное изображение

    Returns:
        np.ndarray: Изображение с текстурой акварельной бумаги
    """
    image_height_int, image_width_int, _ = image_array.shape
    texture_file_path_str = "service_images/paper.png"

    texture_image_array = cv2.imread(texture_file_path_str, cv2.IMREAD_UNCHANGED)

    if texture_image_array is None:
        print(f"Ошибка: файл {texture_file_path_str} не найден!")
        return image_array

    # Подгоняем текстуру под размер изображения
    resized_texture_image_array = resize_image_nearest(texture_image_array, image_width_int, image_height_int)

    # Обработка с альфа-каналом
    num_texture_channels_int = resized_texture_image_array.shape[2]
    if num_texture_channels_int == 4:
        alpha_opacity_array = (resized_texture_image_array[:, :, 3].astype(np.float32) / 255.0)
        texture_bgr_channels_array = resized_texture_image_array[:, :, :3].astype(np.float32)
        input_float_image_array = image_array.astype(np.float32)
        alpha_3channel_array = alpha_opacity_array[:, :, np.newaxis]

        # Смешивание с текстурой
        texture_intensity_float = 0.3
        blended_image_array = (
            input_float_image_array * (1 - alpha_3channel_array * texture_intensity_float) +
            texture_bgr_channels_array * alpha_3channel_array * texture_intensity_float
        )
        return np.clip(blended_image_array, 0, 255).astype(np.uint8)
    else:
        # Обработка без альфа-канала
        return (0.3 * resized_texture_image_array + 0.7 * image_array).astype(np.uint8)

