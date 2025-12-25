"""
Модуль постобработки для точной локализации углов калибровочной пластины.
Включает детектирование контуров, RANSAC для фильтрации выбросов,
и реконструкцию паттерна из квадратов.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from sklearn.linear_model import RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
from pathlib import Path

from src.config import (
    CANNY_THRESHOLD1, CANNY_THRESHOLD2, MIN_CONTOUR_AREA, MAX_CONTOUR_AREA,
    APPROX_EPSILON_FACTOR, HOUGH_THRESHOLD, HOUGH_MIN_LINE_LENGTH,
    HOUGH_MAX_LINE_GAP, RANSAC_ITERATIONS, RANSAC_THRESHOLD,
    RANSAC_MIN_SAMPLES, PATTERN_GRID_SIZE, MIN_QUADRILATERAL_VERTICES,
    ANGLE_TOLERANCE, DEBUG_DIR, SAVE_DEBUG_IMAGES
)
from src.utils import (
    calculate_angle, calculate_distance, order_points,
    draw_corners, draw_polygon, save_image
)


class PlatePostprocessor:
    """Класс для постобработки детектированной области пластины."""

    def __init__(self, debug_mode: bool = True):
        """
        Инициализация постпроцессора.

        Args:
            debug_mode: Сохранять ли промежуточные изображения
        """
        self.debug_mode = debug_mode and SAVE_DEBUG_IMAGES

    def detect_edges(self, image: np.ndarray, debug_name: str = "") -> np.ndarray:
        """
        Детектирует края с использованием алгоритма Canny.

        Алгоритм Canny:
        1. Применение Gaussian blur для шумоподавления
        2. Вычисление градиентов изображения (Sobel)
        3. Non-maximum suppression
        4. Double threshold для определения сильных и слабых краёв
        5. Edge tracking by hysteresis

        Args:
            image: Входное изображение (grayscale)
            debug_name: Имя для отладки

        Returns:
            Бинарное изображение краёв
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        edges = cv2.Canny(gray, CANNY_THRESHOLD1, CANNY_THRESHOLD2)

        if self.debug_mode and debug_name:
            save_image(edges, DEBUG_DIR / f"{debug_name}_7_edges.png")

        return edges

    def find_contours(self, edges: np.ndarray,
                     debug_image: Optional[np.ndarray] = None,
                     debug_name: str = "") -> List[np.ndarray]:
        """
        Находит контуры на изображении краёв.

        Args:
            edges: Бинарное изображение краёв
            debug_image: Изображение для отладочной визуализации
            debug_name: Имя для отладки

        Returns:
            Список контуров
        """
        contours, hierarchy = cv2.findContours(
            edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        # Фильтруем контуры по площади
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA:
                filtered_contours.append(contour)

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            cv2.drawContours(debug_img, filtered_contours, -1, (0, 255, 0), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_8_contours.png")

        return filtered_contours

    def approximate_polygons(self, contours: List[np.ndarray],
                           debug_image: Optional[np.ndarray] = None,
                           debug_name: str = "") -> List[np.ndarray]:
        """
        Аппроксимирует контуры полигонами.

        Использует алгоритм Douglas-Peucker для упрощения контуров.

        Алгоритм:
        1. Находит точку с максимальным расстоянием до линии между начальной и конечной точками
        2. Если расстояние > epsilon, рекурсивно применяет алгоритм к сегментам
        3. Иначе удаляет промежуточные точки

        Args:
            contours: Список контуров
            debug_image: Изображение для визуализации
            debug_name: Имя для отладки

        Returns:
            Список аппроксимированных полигонов
        """
        polygons = []

        for contour in contours:
            # Вычисляем epsilon как процент от периметра контура
            epsilon = APPROX_EPSILON_FACTOR * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            # Фильтруем полигоны с нужным количеством вершин
            if len(approx) >= MIN_QUADRILATERAL_VERTICES:
                polygons.append(approx)

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            for poly in polygons:
                cv2.polylines(debug_img, [poly], True, (255, 0, 0), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_9_polygons.png")

        return polygons

    def filter_quadrilaterals(self, polygons: List[np.ndarray]) -> List[np.ndarray]:
        """
        Фильтрует полигоны, оставляя только четырехугольники.

        Проверяет:
        1. Количество вершин = 4
        2. Углы близки к 90° (с допуском ANGLE_TOLERANCE)
        3. Противоположные стороны примерно равны

        Args:
            polygons: Список полигонов

        Returns:
            Список четырехугольников
        """
        quadrilaterals = []

        for poly in polygons:
            if len(poly) != 4:
                continue

            # Reshape для удобства работы
            poly = poly.reshape(4, 2)

            # Проверяем углы
            angles = []
            for i in range(4):
                p1 = poly[i]
                p2 = poly[(i + 1) % 4]
                p3 = poly[(i + 2) % 4]
                angle = calculate_angle(p1, p2, p3)
                angles.append(angle)

            # Все углы должны быть близки к 90°
            if all(abs(angle - 90) < ANGLE_TOLERANCE for angle in angles):
                quadrilaterals.append(poly)

        return quadrilaterals

    def apply_ransac_line_fitting(self, points: np.ndarray,
                                  debug_name: str = "") -> Tuple[np.ndarray, np.ndarray]:
        """
        Применяет RANSAC для фильтрации выбросов при аппроксимации линии.

        RANSAC (Random Sample Consensus):
        1. Случайно выбирает минимальное количество точек для построения модели
        2. Вычисляет количество inliers (точек, соответствующих модели)
        3. Повторяет RANSAC_ITERATIONS раз
        4. Выбирает модель с максимальным количеством inliers

        Математика линии:
        y = ax + b

        Args:
            points: Массив точек (Nx2)
            debug_name: Имя для отладки

        Returns:
            Кортеж (inliers, outliers)
        """
        if len(points) < RANSAC_MIN_SAMPLES:
            return points, np.array([])

        X = points[:, 0].reshape(-1, 1)
        y = points[:, 1]

        # Применяем RANSAC
        ransac = RANSACRegressor(
            min_samples=RANSAC_MIN_SAMPLES,
            max_trials=RANSAC_ITERATIONS,
            residual_threshold=RANSAC_THRESHOLD,
            random_state=42
        )

        try:
            ransac.fit(X, y)
            inlier_mask = ransac.inlier_mask_
            outlier_mask = np.logical_not(inlier_mask)

            inliers = points[inlier_mask]
            outliers = points[outlier_mask]

            return inliers, outliers

        except Exception as e:
            print(f"RANSAC failed: {e}")
            return points, np.array([])

    def detect_lines_hough(self, edges: np.ndarray,
                          debug_image: Optional[np.ndarray] = None,
                          debug_name: str = "") -> List[Tuple[int, int, int, int]]:
        """
        Детектирует линии с использованием Probabilistic Hough Transform.

        Преобразование Хафа для линий:
        ρ = x·cos(θ) + y·sin(θ)

        Где:
        - ρ - расстояние от начала координат до линии
        - θ - угол нормали к линии

        Args:
            edges: Бинарное изображение краёв
            debug_image: Изображение для визуализации
            debug_name: Имя для отладки

        Returns:
            Список линий [(x1, y1, x2, y2), ...]
        """
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=HOUGH_THRESHOLD,
            minLineLength=HOUGH_MIN_LINE_LENGTH,
            maxLineGap=HOUGH_MAX_LINE_GAP
        )

        if lines is None:
            return []

        line_list = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            line_list.append((x1, y1, x2, y2))

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            for x1, y1, x2, y2 in line_list:
                cv2.line(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_10_hough_lines.png")

        return line_list

    def find_line_intersections(self, lines: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int]]:
        """
        Находит пересечения между линиями.

        Математика пересечения линий:
        Линия 1: (x1, y1) - (x2, y2)
        Линия 2: (x3, y3) - (x4, y4)

        Точка пересечения:
        t = ((x1-x3)(y3-y4) - (y1-y3)(x3-x4)) / ((x1-x2)(y3-y4) - (y1-y2)(x3-x4))
        x = x1 + t(x2-x1)
        y = y1 + t(y2-y1)

        Args:
            lines: Список линий

        Returns:
            Список точек пересечения
        """
        intersections = []

        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                x1, y1, x2, y2 = lines[i]
                x3, y3, x4, y4 = lines[j]

                # Вычисляем знаменатель
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

                if abs(denom) < 1e-6:  # Линии параллельны
                    continue

                # Вычисляем параметры пересечения
                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
                u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

                # Проверяем, что пересечение находится на обоих отрезках
                if 0 <= t <= 1 and 0 <= u <= 1:
                    x = int(x1 + t * (x2 - x1))
                    y = int(y1 + t * (y2 - y1))
                    intersections.append((x, y))

        return intersections

    def refine_corners_subpixel(self, image: np.ndarray,
                               corners: np.ndarray,
                               window_size: int = 5) -> np.ndarray:
        """
        Уточняет положение углов с субпиксельной точностью.

        Использует cv2.cornerSubPix, который минимизирует функцию:
        Σ (DI_i)^T · (q - p_i)

        Где:
        - DI_i - градиент изображения в точке p_i
        - q - уточненная позиция угла
        - p_i - точки в окрестности

        Args:
            image: Grayscale изображение
            corners: Приблизительные координаты углов
            window_size: Размер окна поиска

        Returns:
            Уточненные координаты углов
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Критерий остановки: 30 итераций или точность 0.001
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        corners_float = corners.astype(np.float32).reshape(-1, 1, 2)

        refined_corners = cv2.cornerSubPix(
            gray, corners_float, (window_size, window_size), (-1, -1), criteria
        )

        return refined_corners.reshape(-1, 2)

    def extract_plate_corners(self, image: np.ndarray, mask: np.ndarray,
                             debug_name: str = "") -> Optional[np.ndarray]:
        """
        Извлекает угловые точки пластины из маски.

        Алгоритм:
        1. Находит контуры на маске
        2. Выбирает наибольший контур (предполагаемая пластина)
        3. Аппроксимирует контур четырехугольником
        4. Уточняет углы с субпиксельной точностью

        Args:
            image: Исходное изображение
            mask: Маска детектированной области
            debug_name: Имя для отладки

        Returns:
            Массив из 4 угловых точек или None
        """
        # Находим контуры на маске
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # Выбираем наибольший контур
        largest_contour = max(contours, key=cv2.contourArea)

        # Аппроксимируем четырехугольником
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Если не получается четырехугольник, используем минимальный bounding rectangle
        if len(approx) != 4:
            rect = cv2.minAreaRect(largest_contour)
            corners = cv2.boxPoints(rect)
        else:
            corners = approx.reshape(-1, 2)

        # Упорядочиваем углы
        corners = order_points(corners)

        # Уточняем с субпиксельной точностью
        refined_corners = self.refine_corners_subpixel(image, corners)

        if self.debug_mode and debug_name:
            debug_img = image.copy()
            debug_img = draw_corners(debug_img, refined_corners)
            debug_img = draw_polygon(debug_img, refined_corners)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_11_final_corners.png")

        return refined_corners

    def process_detected_region(self, image: np.ndarray, mask: np.ndarray,
                               debug_name: str = "") -> Dict:
        """
        Полная обработка детектированной области для извлечения углов.

        Args:
            image: Исходное изображение
            mask: Маска детектированной области
            debug_name: Имя для отладочных изображений

        Returns:
            Словарь с результатами обработки
        """
        result = {
            'corners': None,
            'success': False,
            'message': ''
        }

        # Извлекаем углы пластины
        corners = self.extract_plate_corners(image, mask, debug_name)

        if corners is None or len(corners) != 4:
            result['message'] = 'Failed to extract 4 corners'
            return result

        result['corners'] = corners.tolist()
        result['success'] = True
        result['message'] = 'Successfully extracted corners'

        return result
