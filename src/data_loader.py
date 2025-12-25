"""
Модуль загрузки и подготовки данных для обучения модели.
Работает с датасетом из изображений и масок.
"""

import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import albumentations as A
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_IMAGES_DIR, DATASET_MASKS_DIR, IMAGE_SIZE,
    TRAIN_VAL_SPLIT, MODELS_DIR
)
from src.utils import load_image


class PlateDataset:
    """Класс для работы с датасетом калибровочных пластин."""

    def __init__(self, images_dir: Path = DATASET_IMAGES_DIR,
                 masks_dir: Path = DATASET_MASKS_DIR,
                 image_size: int = IMAGE_SIZE):
        """
        Инициализация датасета.

        Args:
            images_dir: Директория с изображениями
            masks_dir: Директория с масками
            image_size: Размер изображения для обучения
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size

        self.image_paths = []
        self.mask_paths = []

        self._load_dataset()

    def _load_dataset(self):
        """Загружает список путей к изображениям и маскам."""
        # Получаем все PNG изображения
        image_files = sorted(self.images_dir.glob("*.png"))

        for img_path in image_files:
            # Ищем соответствующую маску
            mask_path = self.masks_dir / img_path.name

            if mask_path.exists():
                self.image_paths.append(img_path)
                self.mask_paths.append(mask_path)
            else:
                print(f"Warning: Mask not found for {img_path.name}")

        print(f"Loaded {len(self.image_paths)} image-mask pairs")

    def get_augmentation_pipeline(self, is_training: bool = True) -> A.Compose:
        """
        Создает pipeline аугментации данных.

        Аугментации для обучения:
        - Случайное изменение яркости и контраста
        - Случайное изменение гаммы
        - Случайные повороты и отражения
        - Blur и шумы
        - Изменение размера

        Args:
            is_training: Флаг режима обучения

        Returns:
            Pipeline аугментации
        """
        if is_training:
            return A.Compose([
                # Геометрические преобразования
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.2,
                    rotate_limit=15,
                    p=0.5
                ),

                # Цветовые преобразования
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3,
                    p=0.5
                ),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=20,
                    p=0.5
                ),

                # Имитация бликов и overexposure
                A.RandomSunFlare(
                    flare_roi=(0, 0, 1, 1),
                    src_radius=100,
                    p=0.3
                ),

                # Blur и шумы
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.MedianBlur(blur_limit=5, p=1.0),
                ], p=0.3),

                A.GaussNoise(p=0.3),

                # Изменение резкости
                A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),

                # Resize до целевого размера
                A.Resize(self.image_size, self.image_size),
            ])
        else:
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
            ])

    def prepare_yolo_format(self, output_dir: Optional[Path] = None) -> Dict:
        """
        Подготавливает датасет в формате YOLO.

        Структура YOLO датасета:
        dataset/
        ├── images/
        │   ├── train/
        │   └── val/
        └── labels/
            ├── train/
            └── val/

        Args:
            output_dir: Директория для сохранения (если None, используется MODELS_DIR)

        Returns:
            Словарь с информацией о датасете
        """
        if output_dir is None:
            output_dir = MODELS_DIR / "yolo_dataset"

        # Создаем структуру директорий
        train_img_dir = output_dir / "images" / "train"
        val_img_dir = output_dir / "images" / "val"
        train_lbl_dir = output_dir / "labels" / "train"
        val_lbl_dir = output_dir / "labels" / "val"

        for directory in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        # Разделяем на train и validation
        train_indices, val_indices = train_test_split(
            range(len(self.image_paths)),
            test_size=1 - TRAIN_VAL_SPLIT,
            random_state=42
        )

        dataset_info = {
            'train_samples': len(train_indices),
            'val_samples': len(val_indices),
            'total_samples': len(self.image_paths),
            'image_size': self.image_size
        }

        # Обрабатываем train данные
        self._process_split(train_indices, train_img_dir, train_lbl_dir, is_training=True)

        # Обрабатываем validation данные
        self._process_split(val_indices, val_img_dir, val_lbl_dir, is_training=False)

        # Создаем YAML конфигурацию для YOLO
        yaml_config = {
            'path': str(output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'names': {
                0: 'calibration_plate'
            },
            'nc': 1  # Количество классов
        }

        yaml_path = output_dir / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_config, f, default_flow_style=False)

        dataset_info['yaml_path'] = str(yaml_path)

        print(f"YOLO dataset prepared:")
        print(f"  Train samples: {dataset_info['train_samples']}")
        print(f"  Val samples: {dataset_info['val_samples']}")
        print(f"  Config saved to: {yaml_path}")

        return dataset_info

    def _process_split(self, indices: List[int], img_dir: Path,
                      lbl_dir: Path, is_training: bool):
        """
        Обрабатывает разбивку данных (train или val).

        Args:
            indices: Индексы изображений
            img_dir: Директория для изображений
            lbl_dir: Директория для меток
            is_training: Флаг режима обучения
        """
        augmentation = self.get_augmentation_pipeline(is_training)

        for idx in indices:
            img_path = self.image_paths[idx]
            mask_path = self.mask_paths[idx]

            # Загружаем изображение и маску
            image = load_image(img_path)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            # Применяем аугментацию
            augmented = augmentation(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']

            # Убеждаемся, что маска одноканальная и uint8
            if len(aug_mask.shape) == 3 and aug_mask.shape[2] == 3:
                aug_mask = cv2.cvtColor(aug_mask, cv2.COLOR_BGR2GRAY)
            elif len(aug_mask.shape) == 3 and aug_mask.shape[2] == 1:
                aug_mask = aug_mask.squeeze()
            aug_mask = aug_mask.astype(np.uint8)

            # Сохраняем изображение
            output_img_path = img_dir / img_path.name
            cv2.imwrite(str(output_img_path), aug_image)

            # Конвертируем маску в YOLO формат сегментации (polygon)
            polygon = self._mask_to_yolo_polygon(aug_mask)

            if polygon is not None:
                # Сохраняем метки в YOLO формате сегментации
                # Формат: class x1 y1 x2 y2 x3 y3 ... (нормализованные координаты полигона)
                output_lbl_path = lbl_dir / f"{img_path.stem}.txt"
                with open(output_lbl_path, 'w') as f:
                    # Начинаем с class_id (0 для калибровочной пластины)
                    f.write("0")
                    # Добавляем координаты полигона
                    for x, y in polygon:
                        f.write(f" {x:.6f} {y:.6f}")
                    f.write("\n")

    def _mask_to_yolo_polygon(self, mask: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        """
        Конвертирует маску в полигон в формате YOLO для сегментации.

        Args:
            mask: Бинарная маска

        Returns:
            Список нормализованных координат полигона [(x1, y1), (x2, y2), ...]
            или None если маска пустая
        """
        # Получаем размеры изображения
        if len(mask.shape) == 3:
            img_h, img_w = mask.shape[:2]
        else:
            img_h, img_w = mask.shape

        # Находим контуры на маске
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # Берем наибольший контур
        largest_contour = max(contours, key=cv2.contourArea)

        # Упрощаем контур для уменьшения количества точек
        epsilon = 0.005 * cv2.arcLength(largest_contour, True)
        approx_contour = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Извлекаем координаты и нормализуем их
        polygon = []
        for point in approx_contour:
            x, y = point[0]
            # Нормализуем координаты (0-1)
            norm_x = x / img_w
            norm_y = y / img_h
            # Ограничиваем значения диапазоном [0, 1]
            norm_x = max(0.0, min(1.0, norm_x))
            norm_y = max(0.0, min(1.0, norm_y))
            polygon.append((norm_x, norm_y))

        # Проверяем, что у нас есть минимум 3 точки для полигона
        if len(polygon) < 3:
            return None

        return polygon

    def _mask_to_yolo_bbox(self, mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        """
        Конвертирует маску в bounding box в формате YOLO.

        Args:
            mask: Бинарная маска

        Returns:
            Кортеж (x_center, y_center, width, height) в нормализованных координатах
            или None если маска пустая
        """
        # Находим контуры на маске
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # Берем наибольший контур
        largest_contour = max(contours, key=cv2.contourArea)

        # Получаем bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Нормализуем координаты
        # Обрабатываем случай, когда маска может быть 3-канальной
        if len(mask.shape) == 3:
            img_h, img_w = mask.shape[:2]
        else:
            img_h, img_w = mask.shape

        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        width = w / img_w
        height = h / img_h

        return (x_center, y_center, width, height)

    def visualize_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Визуализирует образец из датасета.

        Args:
            idx: Индекс образца

        Returns:
            Кортеж (изображение, маска)
        """
        if idx >= len(self.image_paths):
            raise ValueError(f"Index {idx} out of range")

        image = load_image(self.image_paths[idx])
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)

        return image, mask

    def __len__(self) -> int:
        """Возвращает размер датасета."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        """
        Получает элемент датасета по индексу.

        Args:
            idx: Индекс элемента

        Returns:
            Словарь с изображением и маской
        """
        image = load_image(self.image_paths[idx])
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)

        return {
            'image': image,
            'mask': mask,
            'image_path': str(self.image_paths[idx]),
            'mask_path': str(self.mask_paths[idx])
        }
