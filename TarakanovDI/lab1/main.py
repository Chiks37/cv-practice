from tkinter import Tk, Button, Label, filedialog, simpledialog
from PIL import Image, ImageTk
import numpy as np
import cv2


# Импортируем все функции обработки изображений из модуля filters
from filters import (
    resize_image_nearest,
    apply_sepia_effect,
    apply_vignette_effect,
    select_region_points,
    pixelate_region,
    add_rectangle_frame,
    apply_decorative_frame,
    add_lens_flares,
    apply_watercolor_texture
)


class ImageProcessorApp:
    """
    Графический интерфейс для обработки изображений с набором фильтров.
    
    Атрибуты класса:
        display_max_width_int: Максимальная ширина для отображения
        display_max_height_int: Максимальная высота для отображения
        root_window_obj: Главное окно приложения Tkinter
        original_image_array: Оригинальное изображение (без изменений)
        processed_image_array: Текущее обработанное изображение
        tk_photo_image_obj: Изображение в формате для отображения в Tkinter
        image_container_label: Виджет Label для отображения изображения
    """
    
    def __init__(self, main_window_object):
        """
        Инициализирует приложение обработки изображений.
        
        Args:
            main_window_object: Главное окно Tkinter
        """
        # Настройки отображения окна
        self.display_max_width_int = 800
        self.display_max_height_int = 600
        self.root_window_obj = main_window_object
        self.root_window_obj.title("Обработщик Изображений")
        
        # Хранение изображений в формате numpy array
        self.original_image_array = None
        self.processed_image_array = None
        self.tk_photo_image_obj = None
        
        # Виджет для отображения изображения
        self.image_container_label = None
        
        # Инициализация пользовательского интерфейса
        self._setup_ui()
    
    def _setup_ui(self):
        """Создает и настраивает все элементы пользовательского интерфейса."""
        
        # Контейнер для отображения изображения
        self.image_container_label = Label(self.root_window_obj)
        self.image_container_label.pack()
        
        # Определение кнопок и их функций-обработчиков
        ui_buttons_config_list = [
            ("Загрузить изображение", self.handler_load_image),
            ("Изменить размер", self.handler_resize),
            ("Эффект сепии", self.handler_sepia),
            ("Эффект виньетки", self.handler_vignette),
            ("Пикселизация области", self.handler_pixelate),
            ("Прямоугольная рамка", self.handler_rect_frame),
            ("Фигурная рамка", self.handler_decor_frame),
            ("Блики объектива", self.handler_flares),
            ("Акварельная текстура", self.handler_watercolor),
            ("Сброс изменений", self.handler_reset),
            ("Сохранить результат", self.handler_save),
        ]
        
        # Создаем кнопки поочередно
        for button_label_str, button_callback_function in ui_buttons_config_list:
            button_widget_obj = Button(
                self.root_window_obj, 
                text=button_label_str, 
                command=button_callback_function
            )
            button_widget_obj.pack(fill='x', expand=True)
    
    def handler_load_image(self):
        """
        Обработчик кнопки загрузки изображения.
        Открывает диалог выбора файла и загружает изображение.
        """
        file_path_str = filedialog.askopenfilename(
            title="Выберите файл изображения",
            filetypes=[
                ("Изображения PNG", "*.png"),
                ("Изображения JPEG", "*.jpg"),
                ("Изображения JPEG", "*.jpeg")
            ]
        )
        
        # Если пользователь отменил выбор, выходим
        if not file_path_str:
            return
        
        # Читаем файл в байты и декодируем в изображение
        with open(file_path_str, "rb") as image_file_obj:
            raw_bytes_array = np.asarray(bytearray(image_file_obj.read()), dtype=np.uint8)
            decoded_image_array = cv2.imdecode(raw_bytes_array, cv2.IMREAD_COLOR)
        
        # Проверка успешности загрузки
        if decoded_image_array is None:
            print("Не удалось открыть изображение!")
            return
        
        # Сохраняем оригинал и создаем копию для обработки
        self.original_image_array = decoded_image_array
        self.processed_image_array = decoded_image_array.copy()
        
        # Отображаем загруженное изображение
        self._refresh_display()
    
    def _refresh_display(self):
        """
        Обновляет отображение изображения в интерфейсе.
        Масштабирует изображение для вписывания в окно и конвертирует для Tkinter.
        """
        # Если нет изображения для отображения, ничего не делаем
        if self.processed_image_array is None:
            return
        
        # Конвертация BGR (формат OpenCV) в RGB (формат PIL/Tkinter)
        image_rgb_array = cv2.cvtColor(self.processed_image_array, cv2.COLOR_BGR2RGB)
        pil_image_obj = Image.fromarray(image_rgb_array)
        
        # Получаем текущие размеры изображения
        original_width_int, original_height_int = pil_image_obj.size
        
        # Вычисляем коэффициент масштабирования для вписывания в окно
        scale_factor_float = min(
            self.display_max_width_int / original_width_int,
            self.display_max_height_int / original_height_int,
            1.0
        )
        
        # Вычисляем новые размеры с учетом масштаба
        scaled_width_int = int(original_width_int * scale_factor_float)
        scaled_height_int = int(original_height_int * scale_factor_float)
        
        # Изменяем размер изображения с использованием качественного фильтра
        scaled_pil_image_obj = pil_image_obj.resize(
            (scaled_width_int, scaled_height_int),
            Image.Resampling.LANCZOS
        )
        
        # Создаем объект для отображения в Tkinter
        self.tk_photo_image_obj = ImageTk.PhotoImage(scaled_pil_image_obj)
        
        # Обновляем виджет и сохраняем ссылку (предотвращаем удаление GC)
        self.image_container_label.config(image=self.tk_photo_image_obj)
        self.image_container_label.image = self.tk_photo_image_obj
    
    def handler_resize(self):
        """
        Обработчик изменения разрешения изображения.
        Запрашивает у пользователя новые размеры и применяет фильтр.
        """
        if self.processed_image_array is None:
            return
        
        # Запрашиваем ширину от пользователя через диалоговое окно
        new_width_int = simpledialog.askinteger(
            "Изменение размера",
            "Введите новую ширину в пикселях:",
            minvalue=1,
            maxvalue=4000
        )
        
        # Запрашиваем высоту от пользователя
        new_height_int = simpledialog.askinteger(
            "Изменение размера",
            "Введите новую высоту в пикселях:",
            minvalue=1,
            maxvalue=4000
        )
        
        # Применяем изменение размера если оба значения введены
        if new_width_int is not None and new_height_int is not None:
            self.processed_image_array = resize_image_nearest(
                self.processed_image_array, new_width_int, new_height_int
            )
            self._refresh_display()
    
    def handler_sepia(self):
        """Обработчик эффекта сепии. Применяет фильтр к текущему изображению."""
        if self.processed_image_array is not None:
            self.processed_image_array = apply_sepia_effect(self.processed_image_array)
            self._refresh_display()
    
    def handler_vignette(self):
        """Обработчик эффекта виньетки. Применяет затемнение по краям."""
        if self.processed_image_array is not None:
            self.processed_image_array = apply_vignette_effect(self.processed_image_array)
            self._refresh_display()
    
    def handler_pixelate(self):
        """
        Обработчик пикселизации области.
        Открывает отдельное окно для выбора области мышью.
        """
        if self.processed_image_array is None:
            return
        
        print("Выберите область для пикселизации в отдельном окне...")
        region_coordinates_list = select_region_points(self.processed_image_array.copy())
        self.processed_image_array = pixelate_region(self.processed_image_array, region_coordinates_list)
        self._refresh_display()
    
    def handler_rect_frame(self):
        """
        Обработчик добавления прямоугольной рамки.
        Запрашивает толщину и применяет рамку указанного цвета.
        """
        if self.processed_image_array is None:
            return
        
        # Запрашиваем толщину рамки
        border_thickness_int = simpledialog.askinteger(
            "Настройка рамки",
            "Введите толщину рамки в пикселях:",
            minvalue=1,
            maxvalue=200
        )
        
        if border_thickness_int is not None:
            self.processed_image_array = add_rectangle_frame(
                self.processed_image_array, border_thickness_int
            )
            self._refresh_display()
    
    def handler_decor_frame(self):
        """
        Обработчик добавления фигурной рамки.
        Запрашивает номер рамки и накладывает её на изображение.
        """
        if self.processed_image_array is None:
            return
        
        # Запрашиваем индекс рамки
        frame_index_int = simpledialog.askinteger(
            "Выбор рамки",
            "Введите номер рамки (0-2):",
            minvalue=0,
            maxvalue=2
        )
        
        if frame_index_int is not None:
            self.processed_image_array = apply_decorative_frame(
                self.processed_image_array, frame_index_int
            )
            self._refresh_display()
    
    def handler_flares(self):
        """
        Обработчик эффекта бликов объектива.
        Добавляет текстуру бликов в левый верхний угол.
        """
        if self.processed_image_array is not None:
            self.processed_image_array = add_lens_flares(self.processed_image_array)
            self._refresh_display()
    
    def handler_watercolor(self):
        """
        Обработчик текстуры акварельной бумаги.
        Накладывает текстуру бумаги на изображение.
        """
        if self.processed_image_array is not None:
            self.processed_image_array = apply_watercolor_texture(self.processed_image_array)
            self._refresh_display()
    
    def handler_reset(self):
        """
        Обработчик сброса к оригинальному изображению.
        Отменяет все примененные фильтры.
        """
        if self.original_image_array is not None:
            self.processed_image_array = self.original_image_array.copy()
            self._refresh_display()
    
    def handler_save(self):
        """
        Обработчик сохранения изображения.
        Открывает диалог выбора файла для сохранения результата.
        """
        if self.processed_image_array is None:
            return
        
        save_file_path_str = filedialog.asksaveasfilename(
            title="Сохранение изображения",
            defaultextension=".png",
            filetypes=[
                ("PNG изображение", "*.png"),
                ("JPEG изображение", "*.jpg"),
                ("Все файлы", "*.*")
            ]
        )
        
        if save_file_path_str:
            cv2.imwrite(save_file_path_str, self.processed_image_array)
            print(f"Изображение сохранено: {save_file_path_str}")


def main():
    """
    Точка входа в приложение.
    Создает главное окно, инициализирует приложение и запускает цикл событий.
    """
    # Создаем главное окно приложения
    root_window_obj = Tk()
    
    # Создаем и инициализируем приложение
    application_obj = ImageProcessorApp(root_window_obj)
    
    # Запускаем главный цикл обработки событий
    root_window_obj.mainloop()


if __name__ == "__main__":
    main()
