"""
Модуль предобработки изображений для детектирования калибровочной пластины.
Включает фильтрацию, скользящее окно и подготовку данных.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
from pathlib import Path

from src.config import (
    SLIDING_WINDOW_SIZE, BLUR_KERNEL_SIZE, GAUSSIAN_SIGMA,
    FILTER_OFFSET, DEBUG_DIR, SAVE_DEBUG_IMAGES
)
from src.utils import save_image


class ImagePreprocessor:
    """Класс для предобработки изображений."""

    def __init__(self, debug_mode: bool = True):
        """
        Инициализация препроцессора.

        Args:
            debug_mode: Сохранять ли промежуточные изображения
        """
        self.debug_mode = debug_mode and SAVE_DEBUG_IMAGES

    def apply_sliding_window_filter(self, image: np.ndarray,
                                    window_size: Optional[Tuple[int, int]] = None,
                                    debug_name: str = "") -> np.ndarray:
        """
        Применяет скользящее окно с фильтрацией: blur(source) - source + offset.
        Метод помогает выделить области с резкими переходами яркости.

        Математика:
        filtered = GaussianBlur(I) - I - 128
        Где:
        - GaussianBlur(I) - сглаженное изображение (удаляет высокочастотные компоненты)
        - I - исходное изображение
        - 128 - смещение для центрирования результата

        Args:
            image: Входное изображение
            window_size: Размер окна (если None, используется SLIDING_WINDOW_SIZE)
            debug_name: Имя для сохранения отладочного изображения

        Returns:
            Отфильтрованное изображение
        """
        if window_size is None:
            window_size = SLIDING_WINDOW_SIZE

        # Конвертация в grayscale если нужно
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Применение Gaussian Blur
        blurred = cv2.GaussianBlur(gray, (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE),
                                   GAUSSIAN_SIGMA)

        # Применение формулы: blur - source + offset
        # Используем float для избежания переполнения
        filtered = blurred.astype(np.float32) - gray.astype(np.float32) + FILTER_OFFSET

        # Нормализация в диапазон 0-255
        filtered = np.clip(filtered, 0, 255).astype(np.uint8)

        if self.debug_mode and debug_name:
            save_image(blurred, DEBUG_DIR / f"{debug_name}_1_blurred.png")
            save_image(filtered, DEBUG_DIR / f"{debug_name}_2_filtered.png")

        return filtered

    def enhance_contrast(self, image: np.ndarray, clip_limit: float = 2.0,
                        tile_size: Tuple[int, int] = (8, 8),
                        debug_name: str = "") -> np.ndarray:
        """
        Улучшает контраст с использованием CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Математика:
        CLAHE разбивает изображение на блоки и применяет адаптивное выравнивание гистограммы
        с ограничением контраста для предотвращения усиления шума.

        Args:
            image: Входное изображение
            clip_limit: Порог ограничения контраста
            tile_size: Размер блока для адаптивной гистограммы
            debug_name: Имя для отладки

        Returns:
            Изображение с улучшенным контрастом
        """
        if len(image.shape) == 3:
            # Работаем в LAB цветовом пространстве для лучшего результата
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
            l = clahe.apply(l)

            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
            enhanced = clahe.apply(image)

        if self.debug_mode and debug_name:
            save_image(enhanced, DEBUG_DIR / f"{debug_name}_3_enhanced.png")

        return enhanced

    def reduce_glare(self, image: np.ndarray, debug_name: str = "") -> np.ndarray:
        """
        Уменьшает блики на изображении.

        Алгоритм:
        1. Выделяем яркие области (потенциальные блики)
        2. Применяем морфологическую обработку для расширения областей
        3. Используем inpainting для восстановления текстуры в областях бликов

        Args:
            image: Входное изображение
            debug_name: Имя для отладки

        Returns:
            Изображение с уменьшенными бликами
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Определяем яркие области (блики) - пиксели с яркостью > 240
        _, glare_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)

        # Расширяем маску бликов
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        glare_mask = cv2.dilate(glare_mask, kernel, iterations=2)

        # Применяем inpainting для восстановления областей бликов
        result = cv2.inpaint(image, glare_mask, 3, cv2.INPAINT_TELEA)

        if self.debug_mode and debug_name:
            save_image(glare_mask, DEBUG_DIR / f"{debug_name}_4_glare_mask.png")
            save_image(result, DEBUG_DIR / f"{debug_name}_5_deglared.png")

        return result

    def apply_edge_preserving_filter(self, image: np.ndarray,
                                     d: int = 9, sigma_color: float = 75,
                                     sigma_space: float = 75,
                                     debug_name: str = "") -> np.ndarray:
        """
        Применяет билатеральный фильтр для сглаживания с сохранением краев.

        Математика билатерального фильтра:
        I_filtered(x) = (1/W) * Σ I(xi) * exp(-||xi - x||²/(2σ_s²)) * exp(-|I(xi) - I(x)|²/(2σ_r²))

        Где:
        - σ_s (sigma_space) - пространственная сигма
        - σ_r (sigma_color) - цветовая сигма
        - W - нормализующий множитель

        Args:
            image: Входное изображение
            d: Диаметр окрестности пикселя
            sigma_color: Сигма в цветовом пространстве
            sigma_space: Сигма в пространстве координат
            debug_name: Имя для отладки

        Returns:
            Сглаженное изображение с сохранением краев
        """
        filtered = cv2.bilateralFilter(image, d, sigma_color, sigma_space)

        if self.debug_mode and debug_name:
            save_image(filtered, DEBUG_DIR / f"{debug_name}_6_bilateral.png")

        return filtered

    def preprocess_pipeline(self, image: np.ndarray,
                           debug_name: str = "",
                           reduce_glare_flag: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Полный pipeline предобработки изображения.

        Этапы:
        1. Уменьшение бликов (опционально)
        2. Улучшение контраста (CLAHE)
        3. Скользящее окно с фильтрацией
        4. Билатеральный фильтр

        Args:
            image: Входное изображение
            debug_name: Имя для отладочных изображений
            reduce_glare_flag: Применять ли уменьшение бликов

        Returns:
            Кортеж (предобработанное изображение, отфильтрованное изображение)
        """
        # Шаг 1: Уменьшение бликов
        if reduce_glare_flag:
            deglared = self.reduce_glare(image, debug_name)
        else:
            deglared = image.copy()

        # Шаг 2: Улучшение контраста
        enhanced = self.enhance_contrast(deglared, debug_name=debug_name)

        # Шаг 3: Скользящее окно с фильтрацией
        filtered = self.apply_sliding_window_filter(enhanced, debug_name=debug_name)

        # Шаг 4: Билатеральный фильтр для сглаживания шума
        smoothed = self.apply_edge_preserving_filter(
            cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY) if len(enhanced.shape) == 3 else enhanced,
            debug_name=debug_name
        )

        return smoothed, filtered

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Нормализует изображение в диапазон [0, 1].

        Args:
            image: Входное изображение

        Returns:
            Нормализованное изображение
        """
        return image.astype(np.float32) / 255.0

    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Изменяет размер изображения с сохранением пропорций.

        Args:
            image: Входное изображение
            target_size: Целевой размер (width, height)

        Returns:
            Изображение измененного размера
        """
        return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
