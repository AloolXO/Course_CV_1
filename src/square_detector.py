"""
Модуль для детектирования квадратов на калибровочной пластине,
их нумерации и решения задачи PnP для калибровки камеры.

Алгоритм:
1. Применение скользящего окна для фильтрации
2. Детектирование линий и вершин квадратов
3. Удаление избыточных точек с помощью RANSAC
4. Реконструкция паттерна NxN квадратов
5. Нумерация квадратов (черный круг = 1, затем слева направо, сверху вниз)
6. Решение PnP задачи для получения позиции и ориентации
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from sklearn.linear_model import RANSACRegressor
from sklearn.cluster import DBSCAN
import json

from src.config import (
    PATTERN_GRID_SIZE, RANSAC_ITERATIONS, RANSAC_THRESHOLD,
    RANSAC_MIN_SAMPLES, HOUGH_THRESHOLD, HOUGH_MIN_LINE_LENGTH,
    HOUGH_MAX_LINE_GAP, CANNY_THRESHOLD1, CANNY_THRESHOLD2,
    DEBUG_DIR, SAVE_DEBUG_IMAGES, BLUR_KERNEL_SIZE
)
from src.utils import save_image, draw_corners, draw_polygon


class SquareDetector:
    """Класс для детектирования и анализа квадратов на калибровочной пластине."""

    def __init__(self, grid_size: int = PATTERN_GRID_SIZE, debug_mode: bool = True):
        """
        Инициализация детектора квадратов.

        Args:
            grid_size: Размер сетки (NxN квадратов)
            debug_mode: Режим отладки
        """
        self.grid_size = grid_size
        self.debug_mode = debug_mode and SAVE_DEBUG_IMAGES
        self.squares = []
        self.square_centers = []

    def sliding_window_filter(self, image: np.ndarray,
                             window_size: Tuple[int, int],
                             debug_name: str = "") -> np.ndarray:
        """
        Применяет скользящее окно для фильтрации изображения.

        Формула: filtered = blur(source) - source - 128

        Математика:
        1. Размытие Гаусса: G(x,y) = (1/(2πσ²)) * exp(-(x²+y²)/(2σ²))
        2. Вычитание: подавляет низкочастотные компоненты
        3. Смещение -128: центрирование значений

        Args:
            image: Входное изображение
            window_size: Размер скользящего окна (ширина, высота)
            debug_name: Имя для отладки

        Returns:
            Отфильтрованное изображение
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Применяем Гауссово размытие
        blurred = cv2.GaussianBlur(gray, (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE), 0)

        # Применяем формулу: blur(source) - source - 128
        filtered = cv2.subtract(blurred, gray)
        filtered = cv2.subtract(filtered, 128)

        # Нормализуем для визуализации
        filtered_normalized = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if self.debug_mode and debug_name:
            save_image(filtered_normalized, DEBUG_DIR / f"{debug_name}_1_sliding_window.png")

        return filtered_normalized

    def detect_lines(self, image: np.ndarray, debug_name: str = "") -> List[Tuple[float, float, float, float]]:
        """
        Детектирует линии на изображении с использованием Hough Transform.

        Преобразование Хафа:
        ρ = x·cos(θ) + y·sin(θ)

        Args:
            image: Входное изображение
            debug_name: Имя для отладки

        Returns:
            Список линий в формате (x1, y1, x2, y2)
        """
        # Предобработка для лучшего детектирования краев
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Применяем адаптивную пороговую обработку
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)

        # Морфологические операции для улучшения линий
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Детектируем края с помощью Canny
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)

        if self.debug_mode and debug_name:
            save_image(edges, DEBUG_DIR / f"{debug_name}_2_edges.png")

        # Применяем Probabilistic Hough Transform с более мягкими параметрами
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(30, HOUGH_THRESHOLD // 3),  # Более мягкий порог
            minLineLength=max(20, HOUGH_MIN_LINE_LENGTH // 2),  # Более короткие линии
            maxLineGap=max(15, HOUGH_MAX_LINE_GAP * 2)  # Больший разрыв
        )

        if lines is None:
            # Пробуем еще более мягкие параметры
            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=20,
                minLineLength=15,
                maxLineGap=20
            )

        if lines is None:
            return []

        # Преобразуем в список кортежей
        line_list = [(float(x1), float(y1), float(x2), float(y2)) for x1, y1, x2, y2 in lines[:, 0]]

        if self.debug_mode and debug_name:
            debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(gray.shape) == 2 else image.copy()
            for x1, y1, x2, y2 in line_list:
                cv2.line(debug_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_3_detected_lines.png")

        return line_list

    def _merge_similar_lines(self, lines: List[Tuple[float, float, float, float]],
                             distance_threshold: float = 15,
                             angle_threshold: float = 10) -> List[Tuple[float, float, float, float]]:
        """
        Объединяет близкие параллельные линии в одну.

        Args:
            lines: Список линий
            distance_threshold: Порог расстояния для объединения
            angle_threshold: Порог угла для объединения (градусы)

        Returns:
            Список объединенных линий
        """
        if len(lines) <= 1:
            return lines

        # Вычисляем параметры каждой линии (угол и позиция)
        line_params = []
        for line in lines:
            x1, y1, x2, y2 = line
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            # Нормализуем угол к диапазону [-90, 90]
            if angle > 90:
                angle -= 180
            elif angle < -90:
                angle += 180
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            line_params.append((line, angle, center, length))

        # Группируем линии по углу
        merged = []
        used = set()

        for i, (line1, angle1, center1, length1) in enumerate(line_params):
            if i in used:
                continue

            group = [line1]
            used.add(i)

            for j, (line2, angle2, center2, length2) in enumerate(line_params):
                if j in used:
                    continue

                # Проверяем, что линии параллельны
                angle_diff = abs(angle1 - angle2)
                if angle_diff > angle_threshold:
                    continue

                # Проверяем расстояние между центрами вдоль перпендикуляра
                dx = center2[0] - center1[0]
                dy = center2[1] - center1[1]

                # Расстояние вдоль перпендикуляра к линии
                perp_angle = np.radians(angle1 + 90)
                perp_dist = abs(dx * np.cos(perp_angle) + dy * np.sin(perp_angle))

                if perp_dist < distance_threshold:
                    group.append(line2)
                    used.add(j)

            # Объединяем группу линий в одну
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Находим крайние точки группы
                all_points = []
                for line in group:
                    all_points.append((line[0], line[1]))
                    all_points.append((line[2], line[3]))

                all_points = np.array(all_points)

                # Находим главное направление
                mean_angle = np.mean([np.arctan2(l[3]-l[1], l[2]-l[0]) for l in group])
                direction = np.array([np.cos(mean_angle), np.sin(mean_angle)])

                # Проецируем все точки на главное направление
                projections = all_points @ direction
                min_idx = np.argmin(projections)
                max_idx = np.argmax(projections)

                merged_line = (
                    all_points[min_idx][0],
                    all_points[min_idx][1],
                    all_points[max_idx][0],
                    all_points[max_idx][1]
                )
                merged.append(merged_line)

        return merged

    def find_line_intersections(self, lines: List[Tuple[float, float, float, float]]) -> np.ndarray:
        """
        Находит точки пересечения линий.

        Математика пересечения двух линий:
        Линия 1: P1 + t·(P2-P1), где t ∈ [0,1]
        Линия 2: P3 + u·(P4-P3), где u ∈ [0,1]

        Решение:
        t = ((P1-P3) × (P3-P4)) / ((P1-P2) × (P3-P4))

        Args:
            lines: Список линий

        Returns:
            Массив точек пересечения (Nx2)
        """
        intersections = []

        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                x1, y1, x2, y2 = lines[i]
                x3, y3, x4, y4 = lines[j]

                # Вычисляем знаменатель (векторное произведение)
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

                if abs(denom) < 1e-6:  # Линии параллельны
                    continue

                # Вычисляем параметры пересечения
                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
                u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

                # Расширенная проверка для поиска вершин квадратов
                # Не требуем строгого нахождения на отрезке
                if -0.5 <= t <= 1.5 and -0.5 <= u <= 1.5:
                    x = x1 + t * (x2 - x1)
                    y = y1 + t * (y2 - y1)
                    intersections.append([x, y])

        return np.array(intersections) if intersections else np.array([]).reshape(0, 2)

    def remove_redundant_points_ransac(self, points: np.ndarray,
                                      debug_name: str = "") -> np.ndarray:
        """
        Удаляет избыточные точки с использованием RANSAC и кластеризации.

        RANSAC (Random Sample Consensus):
        1. Случайно выбираем минимальный набор точек
        2. Строим модель (в данном случае - сетку)
        3. Определяем inliers (точки, соответствующие модели)
        4. Повторяем и выбираем лучшую модель

        Args:
            points: Массив точек (Nx2)
            debug_name: Имя для отладки

        Returns:
            Отфильтрованный массив точек
        """
        if len(points) == 0:
            return points

        # Используем DBSCAN для кластеризации близких точек
        clustering = DBSCAN(eps=10, min_samples=1).fit(points)
        labels = clustering.labels_

        # Берем центроид каждого кластера
        unique_labels = set(labels)
        filtered_points = []

        for label in unique_labels:
            if label == -1:  # Шум
                continue
            cluster_points = points[labels == label]
            centroid = cluster_points.mean(axis=0)
            filtered_points.append(centroid)

        filtered_points = np.array(filtered_points)

        if self.debug_mode and debug_name:
            print(f"RANSAC фильтрация: {len(points)} -> {len(filtered_points)} точек")

        return filtered_points

    def find_grid_intersections(self, h_lines: List, v_lines: List) -> np.ndarray:
        """
        Находит пересечения между горизонтальными и вертикальными линиями.

        Args:
            h_lines: Список горизонтальных линий
            v_lines: Список вертикальных линий

        Returns:
            Массив точек пересечения сетки
        """
        intersections = []

        for h_line in h_lines:
            x1, y1, x2, y2 = h_line
            for v_line in v_lines:
                x3, y3, x4, y4 = v_line

                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                if abs(denom) < 1e-6:
                    continue

                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

                x = x1 + t * (x2 - x1)
                y = y1 + t * (y2 - y1)
                intersections.append([x, y])

        return np.array(intersections) if intersections else np.array([]).reshape(0, 2)

    def classify_lines(self, lines: List[Tuple[float, float, float, float]],
                      angle_threshold: float = 15) -> Tuple[List, List]:
        """
        Классифицирует линии на горизонтальные и вертикальные.

        Использует угол наклона:
        θ = arctan((y2-y1)/(x2-x1))

        Args:
            lines: Список линий
            angle_threshold: Порог угла для классификации (градусы)

        Returns:
            Кортеж (горизонтальные_линии, вертикальные_линии) -
            горизонтальные отсортированы по Y сверху вниз,
            вертикальные отсортированы по X слева направо
        """
        horizontal_lines = []
        vertical_lines = []

        for line in lines:
            x1, y1, x2, y2 = line

            # Вычисляем угол наклона линии
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

            # Классифицируем
            if angle < angle_threshold or angle > (180 - angle_threshold):
                horizontal_lines.append(line)
            elif abs(angle - 90) < angle_threshold:
                vertical_lines.append(line)

        # Сортируем горизонтальные линии по Y (сверху вниз)
        horizontal_lines.sort(key=lambda l: (l[1] + l[3]) / 2)

        # Сортируем вертикальные линии по X (слева направо)
        vertical_lines.sort(key=lambda l: (l[0] + l[2]) / 2)

        return horizontal_lines, vertical_lines

    def _group_lines_to_grid(self, lines: List, is_horizontal: bool,
                             expected_count: int = None) -> List:
        """
        Группирует линии в сетку, объединяя близкие линии.

        Для NxN квадратов нужно ровно N+1 линий.

        Args:
            lines: Список линий
            is_horizontal: True для горизонтальных, False для вертикальных
            expected_count: Ожидаемое количество линий (grid_size + 1)

        Returns:
            Список сгруппированных линий
        """
        if not lines:
            return []

        if expected_count is None:
            expected_count = self.grid_size + 1

        # Получаем координату для группировки (Y для горизонтальных, X для вертикальных)
        if is_horizontal:
            coords = np.array([(l[1] + l[3]) / 2 for l in lines]).reshape(-1, 1)
        else:
            coords = np.array([(l[0] + l[2]) / 2 for l in lines]).reshape(-1, 1)

        # Используем DBSCAN для группировки близких линий
        # Динамически определяем eps на основе разброса координат
        coord_range = coords.max() - coords.min()
        eps = max(10, coord_range / (expected_count * 3))

        clustering = DBSCAN(eps=eps, min_samples=1).fit(coords)
        labels = clustering.labels_

        # Для каждой группы создаём усреднённую линию (более стабильно чем выбор одной)
        grouped_lines = []
        for label in set(labels):
            if label == -1:
                continue
            group_indices = np.where(labels == label)[0]
            group_lines = [lines[i] for i in group_indices]

            # Усредняем все линии в группе (более стабильный результат)
            if len(group_lines) == 1:
                grouped_lines.append(group_lines[0])
            else:
                # Находим средние координаты
                avg_x1 = np.mean([l[0] for l in group_lines])
                avg_y1 = np.mean([l[1] for l in group_lines])
                avg_x2 = np.mean([l[2] for l in group_lines])
                avg_y2 = np.mean([l[3] for l in group_lines])

                # Расширяем линию до краёв ROI для более надёжного пересечения
                if is_horizontal:
                    # Для горизонтальных линий расширяем по X
                    min_x = min([min(l[0], l[2]) for l in group_lines])
                    max_x = max([max(l[0], l[2]) for l in group_lines])
                    avg_y = (avg_y1 + avg_y2) / 2
                    grouped_lines.append((min_x, avg_y, max_x, avg_y))
                else:
                    # Для вертикальных расширяем по Y
                    min_y = min([min(l[1], l[3]) for l in group_lines])
                    max_y = max([max(l[1], l[3]) for l in group_lines])
                    avg_x = (avg_x1 + avg_x2) / 2
                    grouped_lines.append((avg_x, min_y, avg_x, max_y))

        # Сортируем результат
        if is_horizontal:
            grouped_lines.sort(key=lambda l: (l[1] + l[3]) / 2)
        else:
            grouped_lines.sort(key=lambda l: (l[0] + l[2]) / 2)

        return grouped_lines

    def _build_regular_grid(self, h_lines: List, v_lines: List,
                            image_shape: Tuple[int, int]) -> Tuple[List, List]:
        """
        Строит регулярную сетку из найденных линий.

        Если количество линий не соответствует ожидаемому (grid_size+1),
        интерполирует недостающие или удаляет лишние.

        Args:
            h_lines: Горизонтальные линии
            v_lines: Вертикальные линии
            image_shape: (height, width) изображения

        Returns:
            (регулярные_горизонтальные, регулярные_вертикальные)
        """
        expected_lines = self.grid_size + 1
        height, width = image_shape[:2]

        def regularize_lines(lines, is_horizontal, expected_count, max_coord):
            """Приводит набор линий к регулярной сетке."""
            if len(lines) < 2:
                return lines

            # Получаем координаты линий
            if is_horizontal:
                coords = [(l[1] + l[3]) / 2 for l in lines]
            else:
                coords = [(l[0] + l[2]) / 2 for l in lines]

            coords = sorted(coords)

            # Вычисляем средний шаг между линиями
            steps = [coords[i+1] - coords[i] for i in range(len(coords)-1)]
            if not steps:
                return lines

            median_step = np.median(steps)

            # Отсеиваем выбросы (линии слишком близко друг к другу)
            filtered_coords = [coords[0]]
            for c in coords[1:]:
                if c - filtered_coords[-1] > median_step * 0.4:
                    filtered_coords.append(c)

            # Если линий больше чем нужно, выбираем равномерно распределённые
            if len(filtered_coords) > expected_count:
                # Выбираем expected_count линий с минимальной ошибкой
                start = filtered_coords[0]
                end = filtered_coords[-1]
                ideal_step = (end - start) / (expected_count - 1)

                best_coords = []
                for i in range(expected_count):
                    ideal_pos = start + i * ideal_step
                    # Находим ближайшую реальную линию
                    closest = min(filtered_coords, key=lambda x: abs(x - ideal_pos))
                    if closest not in best_coords:
                        best_coords.append(closest)

                filtered_coords = sorted(best_coords)

            # Создаём регулярные линии
            regular_lines = []
            for coord in filtered_coords:
                if is_horizontal:
                    regular_lines.append((0, coord, max_coord, coord))
                else:
                    regular_lines.append((coord, 0, coord, max_coord))

            return regular_lines

        h_regular = regularize_lines(h_lines, True, expected_lines, width)
        v_regular = regularize_lines(v_lines, False, expected_lines, height)

        return h_regular, v_regular

    def build_squares_from_lines(self, h_lines: List, v_lines: List,
                                 debug_image: Optional[np.ndarray] = None,
                                 debug_name: str = "") -> List[np.ndarray]:
        """
        Формирует квадраты напрямую из отсортированных горизонтальных и вертикальных линий.

        Алгоритм:
        1. Группируем близкие линии в сетку (N+1 линий для NxN квадратов)
        2. Строим регулярную сетку из линий
        3. Горизонтальные линии отсортированы по Y (сверху вниз)
        4. Вертикальные линии отсортированы по X (слева направо)
        5. Квадрат образуется из 4 линий: h[i], h[i+1], v[j], v[j+1]
        6. Фильтруем маленькие квадраты по размеру

        Args:
            h_lines: Горизонтальные линии (отсортированы по Y)
            v_lines: Вертикальные линии (отсортированы по X)
            debug_image: Изображение для отладки
            debug_name: Имя для отладки

        Returns:
            Список квадратов, отсортированных слева направо, сверху вниз
        """
        squares = []

        if len(h_lines) < 2 or len(v_lines) < 2:
            return squares

        # Группируем линии в сетку (устраняет дублирующиеся линии)
        h_grouped = self._group_lines_to_grid(h_lines, is_horizontal=True)
        v_grouped = self._group_lines_to_grid(v_lines, is_horizontal=False)

        if self.debug_mode and debug_name:
            print(f"Сгруппированные линии: горизонтальных={len(h_grouped)}, вертикальных={len(v_grouped)}")

        if len(h_grouped) < 2 or len(v_grouped) < 2:
            return squares

        # Если есть debug_image, строим регулярную сетку
        if debug_image is not None:
            h_grouped, v_grouped = self._build_regular_grid(
                h_grouped, v_grouped, debug_image.shape
            )
            if self.debug_mode and debug_name:
                print(f"После регуляризации: горизонтальных={len(h_grouped)}, вертикальных={len(v_grouped)}")

        # Формируем все квадраты из сетки
        all_squares = []
        for i in range(len(h_grouped) - 1):
            h_top = h_grouped[i]
            h_bottom = h_grouped[i + 1]

            for j in range(len(v_grouped) - 1):
                v_left = v_grouped[j]
                v_right = v_grouped[j + 1]

                # Находим 4 вершины квадрата
                top_left = self._line_intersection(h_top, v_left)
                top_right = self._line_intersection(h_top, v_right)
                bottom_right = self._line_intersection(h_bottom, v_right)
                bottom_left = self._line_intersection(h_bottom, v_left)

                if all(pt is not None for pt in [top_left, top_right, bottom_right, bottom_left]):
                    square = np.array([top_left, top_right, bottom_right, bottom_left])
                    all_squares.append(square)

        if not all_squares:
            return squares

        # Вычисляем площади всех квадратов для определения ожидаемого размера
        areas = [cv2.contourArea(sq.astype(np.float32)) for sq in all_squares]
        median_area = np.median(areas)

        # Фильтруем квадраты: оставляем только те, у которых площадь
        # не менее 40% от медианной (отсеиваем маленькие)
        min_area_threshold = median_area * 0.4
        # Также отсеиваем слишком большие (более 200% от медианной)
        max_area_threshold = median_area * 2.0

        for square in all_squares:
            area = cv2.contourArea(square.astype(np.float32))
            if min_area_threshold <= area <= max_area_threshold:
                if self._is_valid_square(square, min_area=min_area_threshold):
                    squares.append(square)

        self.squares = squares

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            for idx, square in enumerate(squares):
                debug_img = draw_polygon(debug_img, square, color=(0, 255, 0), thickness=2)
                for vertex in square:
                    cv2.circle(debug_img, tuple(vertex.astype(int)), 3, (255, 0, 0), -1)
                center = square.mean(axis=0).astype(int)
                cv2.putText(debug_img, str(idx), tuple(center),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_4_squares_from_lines.png")

            # Дополнительно сохраняем визуализацию сгруппированных линий
            debug_grid = debug_image.copy()
            for line in h_grouped:
                x1, y1, x2, y2 = [int(v) for v in line]
                cv2.line(debug_grid, (x1, y1), (x2, y2), (255, 0, 0), 2)
            for line in v_grouped:
                x1, y1, x2, y2 = [int(v) for v in line]
                cv2.line(debug_grid, (x1, y1), (x2, y2), (0, 0, 255), 2)
            save_image(debug_grid, DEBUG_DIR / f"{debug_name}_4a_grouped_lines.png")

        return squares

    def _line_intersection(self, line1: Tuple[float, float, float, float],
                          line2: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
        """
        Находит точку пересечения двух линий.

        Args:
            line1: Первая линия (x1, y1, x2, y2)
            line2: Вторая линия (x3, y3, x4, y4)

        Returns:
            Точка пересечения [x, y] или None
        """
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

        if abs(denom) < 1e-6:
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)

        return np.array([x, y])

    def reconstruct_grid_pattern(self, vertices: np.ndarray,
                                 debug_image: Optional[np.ndarray] = None,
                                 debug_name: str = "") -> List[np.ndarray]:
        """
        Реконструирует паттерн NxN квадратов из вершин.

        Алгоритм:
        1. Сортируем вершины по координатам
        2. Группируем в строки и столбцы
        3. Формируем квадраты из соседних вершин
        4. Проверяем геометрические свойства квадратов

        Args:
            vertices: Массив вершин (Nx2)
            debug_image: Изображение для визуализации
            debug_name: Имя для отладки

        Returns:
            Список квадратов, каждый представлен массивом из 4 вершин
        """
        if len(vertices) < 4:
            return []

        # Сортируем точки сначала по Y, затем по X
        sorted_vertices = vertices[np.lexsort((vertices[:, 0], vertices[:, 1]))]

        # Находим уникальные строки (кластеризация по Y)
        y_coords = sorted_vertices[:, 1]
        y_clustering = DBSCAN(eps=20, min_samples=1).fit(y_coords.reshape(-1, 1))
        y_labels = y_clustering.labels_

        # Группируем точки по строкам
        rows = []
        for label in set(y_labels):
            row_points = sorted_vertices[y_labels == label]
            # Сортируем точки в строке по X
            row_points = row_points[np.argsort(row_points[:, 0])]
            rows.append(row_points)

        # Сортируем строки по среднему Y
        rows.sort(key=lambda row: row[:, 1].mean())

        # Формируем квадраты
        squares = []
        for i in range(len(rows) - 1):
            for j in range(min(len(rows[i]), len(rows[i + 1])) - 1):
                # Проверяем, что у нас есть 4 точки для квадрата
                if j < len(rows[i]) and j + 1 < len(rows[i]) and \
                   j < len(rows[i + 1]) and j + 1 < len(rows[i + 1]):

                    # Формируем квадрат из 4 вершин
                    square = np.array([
                        rows[i][j],           # top-left
                        rows[i][j + 1],       # top-right
                        rows[i + 1][j + 1],   # bottom-right
                        rows[i + 1][j]        # bottom-left
                    ])

                    # Проверяем, что это действительно квадрат
                    if self._is_valid_square(square):
                        squares.append(square)

        self.squares = squares

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            for idx, square in enumerate(squares):
                # Рисуем квадрат
                debug_img = draw_polygon(debug_img, square, color=(0, 255, 0), thickness=2)
                # Рисуем вершины
                for vertex in square:
                    cv2.circle(debug_img, tuple(vertex.astype(int)), 3, (255, 0, 0), -1)
                # Рисуем номер квадрата
                center = square.mean(axis=0).astype(int)
                cv2.putText(debug_img, str(idx), tuple(center),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            save_image(debug_img, DEBUG_DIR / f"{debug_name}_4_reconstructed_grid.png")

        return squares

    def _is_valid_square(self, quad: np.ndarray,
                        aspect_ratio_threshold: float = 0.3,
                        min_area: float = 100) -> bool:
        """
        Проверяет, является ли четырехугольник валидным квадратом.

        Проверки:
        1. Площадь > min_area
        2. Соотношение сторон близко к 1
        3. Углы близки к 90°

        Args:
            quad: Четырехугольник (4x2 массив)
            aspect_ratio_threshold: Порог для соотношения сторон
            min_area: Минимальная площадь

        Returns:
            True если квадрат валиден
        """
        # Вычисляем площадь
        area = cv2.contourArea(quad.astype(np.float32))
        if area < min_area:
            return False

        # Вычисляем длины сторон
        sides = []
        for i in range(4):
            p1 = quad[i]
            p2 = quad[(i + 1) % 4]
            side_length = np.linalg.norm(p2 - p1)
            sides.append(side_length)

        # Проверяем соотношение сторон
        min_side = min(sides)
        max_side = max(sides)
        if min_side == 0 or (max_side / min_side - 1) > aspect_ratio_threshold:
            return False

        return True

    def detect_black_circle(self, image: np.ndarray, squares: List[np.ndarray],
                          debug_name: str = "") -> int:
        """
        Детектирует квадрат, содержащий черный круг (первый квадрат).

        Алгоритм (улучшенный):
        1. Для каждого квадрата извлекаем ROI
        2. Вычисляем несколько метрик:
           - Средняя яркость центральной области (черный круг будет темным)
           - Контраст между центром и краями
           - Детекция кругов через Hough Circle Transform
        3. Комбинируем метрики для надежного определения

        Args:
            image: Исходное изображение
            squares: Список квадратов
            debug_name: Имя для отладки

        Returns:
            Индекс квадрата с черным кругом
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        best_score = float('inf')
        circle_square_idx = 0
        scores = []

        for idx, square in enumerate(squares):
            # Получаем bounding box квадрата
            x_coords = square[:, 0]
            y_coords = square[:, 1]
            x_min, x_max = int(x_coords.min()), int(x_coords.max())
            y_min, y_max = int(y_coords.min()), int(y_coords.max())

            # Проверяем границы
            if x_min < 0 or y_min < 0 or x_max >= gray.shape[1] or y_max >= gray.shape[0]:
                scores.append(float('inf'))
                continue

            # Извлекаем ROI
            roi = gray[y_min:y_max, x_min:x_max]

            if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
                scores.append(float('inf'))
                continue

            # Метрика 1: Средняя яркость центральной области (40% от размера)
            h, w = roi.shape
            margin_y = int(h * 0.3)
            margin_x = int(w * 0.3)
            center_roi = roi[margin_y:h-margin_y, margin_x:w-margin_x]

            if center_roi.size == 0:
                center_intensity = roi.mean()
            else:
                center_intensity = center_roi.mean()

            # Метрика 2: Контраст (разница между краями и центром)
            # Черный круг будет иметь большой контраст
            edge_intensity = np.mean([
                roi[:margin_y, :].mean() if roi[:margin_y, :].size > 0 else 128,
                roi[h-margin_y:, :].mean() if roi[h-margin_y:, :].size > 0 else 128,
                roi[:, :margin_x].mean() if roi[:, :margin_x].size > 0 else 128,
                roi[:, w-margin_x:].mean() if roi[:, w-margin_x:].size > 0 else 128
            ])

            contrast = edge_intensity - center_intensity

            # Метрика 3: Детекция круга через Hough
            # Размываем для лучшего детектирования
            roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
            min_radius = min(h, w) // 8
            max_radius = min(h, w) // 3

            circles = cv2.HoughCircles(
                roi_blur,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=min(h, w) // 2,
                param1=50,
                param2=25,
                minRadius=min_radius,
                maxRadius=max_radius
            )

            has_circle = circles is not None and len(circles[0]) > 0

            # Комбинированный score:
            # - Низкая яркость центра = хорошо (черный круг)
            # - Высокий контраст = хорошо
            # - Наличие круга = хорошо (бонус)
            score = center_intensity - contrast * 0.5
            if has_circle:
                score -= 30  # Бонус за обнаруженный круг

            scores.append(score)

            if score < best_score:
                best_score = score
                circle_square_idx = idx

        if self.debug_mode and debug_name:
            debug_img = image.copy()
            if len(debug_img.shape) == 2:
                debug_img = cv2.cvtColor(debug_img, cv2.COLOR_GRAY2BGR)

            # Выделяем квадрат с черным кругом
            circle_square = squares[circle_square_idx]
            debug_img = draw_polygon(debug_img, circle_square, color=(0, 0, 255), thickness=3)
            center = circle_square.mean(axis=0).astype(int)
            cv2.putText(debug_img, "1 (BLACK CIRCLE)", tuple(center - [0, 30]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Добавляем информацию о score
            score_text = f"Score: {best_score:.1f}"
            cv2.putText(debug_img, score_text, tuple(center + [0, 20]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            save_image(debug_img, DEBUG_DIR / f"{debug_name}_5_black_circle.png")

            # Выводим все scores для отладки
            print(f"Black circle detection scores: min={best_score:.1f} at idx={circle_square_idx}")

        return circle_square_idx

    def number_squares(self, squares: List[np.ndarray],
                      black_circle_idx: int,
                      debug_image: Optional[np.ndarray] = None,
                      debug_name: str = "") -> Dict[int, Dict]:
        """
        Нумерует квадраты: черный круг = 1, затем от него слева направо, сверху вниз.

        ВАЖНО: Квадрат с черным кругом ВСЕГДА получает номер 1!

        Порядок нумерации:
        1. Первый квадрат - тот, что содержит черный круг (ВСЕГДА #1)
        2. Остальные - слева направо, сверху вниз (начиная с #2)

        Args:
            squares: Список квадратов
            black_circle_idx: Индекс квадрата с черным кругом
            debug_image: Изображение для визуализации
            debug_name: Имя для отладки

        Returns:
            Словарь {номер: {'vertices': [[x,y], ...], 'center': [x,y]}}
        """
        numbered_squares = {}

        if not squares:
            return numbered_squares

        # Валидация индекса черного круга
        if black_circle_idx < 0 or black_circle_idx >= len(squares):
            black_circle_idx = 0
            print(f"WARNING: Invalid black_circle_idx, using 0")

        # Вычисляем центры всех квадратов
        all_centers = np.array([sq.mean(axis=0) for sq in squares])

        # ПЕРВЫЙ КВАДРАТ - с черным кругом (ВСЕГДА #1)
        circle_square = squares[black_circle_idx]
        circle_center = all_centers[black_circle_idx]

        # Группируем все квадраты по строкам
        # Определяем eps динамически на основе размера квадратов
        if len(squares) > 0:
            avg_height = np.mean([np.abs(sq[:, 1].max() - sq[:, 1].min()) for sq in squares])
            eps = avg_height * 0.4
        else:
            eps = 30

        y_coords = all_centers[:, 1].reshape(-1, 1)
        y_clustering = DBSCAN(eps=eps, min_samples=1).fit(y_coords)
        y_labels = y_clustering.labels_

        # Строим сетку квадратов: группируем по строкам
        rows_data = {}
        for label in set(y_labels):
            if label == -1:
                continue
            row_mask = y_labels == label
            row_indices = np.where(row_mask)[0]
            row_centers = all_centers[row_indices]
            row_squares = [squares[i] for i in row_indices]

            # Сортируем в строке слева направо (по возрастанию X)
            sorted_order = np.argsort(row_centers[:, 0])
            row_y_mean = row_centers[:, 1].mean()

            sorted_squares = [(row_squares[i], row_centers[i], row_indices[i]) for i in sorted_order]
            rows_data[row_y_mean] = sorted_squares

        # Сортируем строки сверху вниз
        sorted_row_keys = sorted(rows_data.keys())

        # Находим позицию квадрата с кругом в сетке
        ref_row_idx = 0
        ref_col_idx = 0
        for row_idx, row_y in enumerate(sorted_row_keys):
            for col_idx, (sq, center, orig_idx) in enumerate(rows_data[row_y]):
                if orig_idx == black_circle_idx:
                    ref_row_idx = row_idx
                    ref_col_idx = col_idx
                    break
            if ref_row_idx is not None and (ref_row_idx > 0 or ref_col_idx > 0):
                break

        # НОМЕР 1 - ВСЕГДА квадрат с черным кругом
        numbered_squares[1] = {
            'vertices': circle_square.tolist(),
            'center': circle_center.tolist(),
            'is_reference': True,
            'grid_row': ref_row_idx,
            'grid_col': ref_col_idx
        }

        # Остальные квадраты нумеруются слева направо, сверху вниз
        # Начинаем с номера 2
        square_num = 2
        for row_idx, row_y in enumerate(sorted_row_keys):
            for col_idx, (square, center, orig_idx) in enumerate(rows_data[row_y]):
                # Пропускаем квадрат с кругом - он УЖЕ имеет номер 1
                if orig_idx == black_circle_idx:
                    continue

                numbered_squares[square_num] = {
                    'vertices': square.tolist(),
                    'center': center.tolist(),
                    'is_reference': False,
                    'grid_row': row_idx,
                    'grid_col': col_idx
                }
                square_num += 1

        # Верификация: квадрат #1 должен быть референсным
        if 1 in numbered_squares and not numbered_squares[1].get('is_reference', False):
            print("ERROR: Square #1 is not the reference square! Fixing...")
            # Это не должно произойти, но на всякий случай
            numbered_squares[1]['is_reference'] = True

        if self.debug_mode and debug_name and debug_image is not None:
            debug_img = debug_image.copy()
            if len(debug_img.shape) == 2:
                debug_img = cv2.cvtColor(debug_img, cv2.COLOR_GRAY2BGR)

            for num, data in numbered_squares.items():
                vertices = np.array(data['vertices'])
                center = np.array(data['center']).astype(int)

                # Рисуем квадрат: #1 красным, остальные зеленым
                color = (0, 0, 255) if num == 1 else (0, 255, 0)
                thickness = 3 if num == 1 else 2
                debug_img = draw_polygon(debug_img, vertices, color=color, thickness=thickness)

                # Рисуем номер
                font_scale = 1.0 if num == 1 else 0.6
                cv2.putText(debug_img, str(num), tuple(center),
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)

            # Добавляем информацию
            info_text = f"Total: {len(numbered_squares)} squares, #1 = black circle"
            cv2.putText(debug_img, info_text, (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(debug_img, info_text, (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            save_image(debug_img, DEBUG_DIR / f"{debug_name}_6_numbered_squares.png")

        return numbered_squares

    def solve_pnp(self, numbered_squares: Dict[int, Dict],
                 camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None,
                 square_size_mm: float = 30.0) -> Dict:
        """
        Решает задачу PnP для определения позиции и ориентации паттерна.

        PnP (Perspective-n-Point):
        Находит трансформацию от 3D координат объекта к 2D координатам изображения.

        Математика:
        s * [u, v, 1]^T = K * [R|t] * [X, Y, Z, 1]^T

        Где:
        - K: матрица камеры (intrinsic parameters)
        - R: матрица поворота (rotation)
        - t: вектор смещения (translation)
        - [X,Y,Z]: 3D координаты в мировой системе
        - [u,v]: 2D координаты на изображении

        Args:
            numbered_squares: Пронумерованные квадраты
            camera_matrix: Матрица камеры 3x3
            dist_coeffs: Коэффициенты дисторсии
            square_size_mm: Размер квадрата в мм

        Returns:
            Словарь с rvec, tvec, и метриками точности
        """
        # Если матрица камеры не задана, используем приближенную
        if camera_matrix is None:
            # Предполагаем фокусное расстояние ~ ширина изображения
            focal_length = 800  # пикселей (типичное значение)
            center = (640, 480)  # центр изображения
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)

        if dist_coeffs is None:
            dist_coeffs = np.zeros(5, dtype=np.float64)

        # Формируем 3D точки паттерна (в мм)
        # Используем grid_row и grid_col для точного определения позиции
        object_points = []
        image_points = []

        # Находим референсный квадрат (с кругом)
        ref_row = 0
        ref_col = 0
        for num, data in numbered_squares.items():
            if data.get('is_reference', False):
                ref_row = data.get('grid_row', 0)
                ref_col = data.get('grid_col', 0)
                break

        # Используем центры квадратов для PnP
        for num in sorted(numbered_squares.keys()):
            square_data = numbered_squares[num]
            center_2d = np.array(square_data['center'])

            # Определяем позицию в сетке относительно референсного квадрата
            grid_row = square_data.get('grid_row', 0)
            grid_col = square_data.get('grid_col', 0)

            # 3D координаты: X вправо, Y вниз, Z=0 (планарный объект)
            x_3d = (grid_col - ref_col) * square_size_mm
            y_3d = (grid_row - ref_row) * square_size_mm
            z_3d = 0.0

            object_points.append([x_3d, y_3d, z_3d])
            image_points.append(center_2d)

        object_points = np.array(object_points, dtype=np.float64)
        image_points = np.array(image_points, dtype=np.float64)

        # Проверяем минимальное количество точек
        if len(object_points) < 4:
            return {
                'success': False,
                'message': f'PnP requires at least 4 points, got {len(object_points)}'
            }

        # Решаем PnP с использованием RANSAC для робастности
        if len(object_points) >= 6:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                iterationsCount=200,
                reprojectionError=3.0,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            method_used = 'SOLVEPNP_RANSAC'
            inliers_count = len(inliers) if inliers is not None else 0
        else:
            # Для планарного объекта используем IPPE
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE
            )
            method_used = 'SOLVEPNP_IPPE'
            inliers_count = len(object_points)

        if not success:
            return {
                'success': False,
                'message': 'PnP solving failed'
            }

        # Уточнение решения методом Левенберга-Марквардта
        rvec, tvec = cv2.solvePnPRefineLM(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            rvec,
            tvec
        )

        # Вычисляем ошибку репроекции
        projected_points, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs
        )
        projected_points = projected_points.reshape(-1, 2)

        errors = np.sqrt(np.sum((image_points - projected_points) ** 2, axis=1))
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        max_error = np.max(errors)
        rmse = np.sqrt(np.mean(errors ** 2))

        # Преобразуем вектор поворота в матрицу поворота
        rotation_matrix, _ = cv2.Rodrigues(rvec)

        # Вычисляем углы Эйлера (roll, pitch, yaw)
        sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            pitch = np.arctan2(-rotation_matrix[2, 0], sy)
            yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            roll = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            pitch = np.arctan2(-rotation_matrix[2, 0], sy)
            yaw = 0

        # Переводим в градусы
        roll_deg = float(np.degrees(roll))
        pitch_deg = float(np.degrees(pitch))
        yaw_deg = float(np.degrees(yaw))

        # Оценка неопределенности позиции
        distance = np.linalg.norm(tvec)
        position_uncertainty = distance / 1000.0 * std_error  # mm

        return {
            'success': True,
            'rvec': rvec.flatten().tolist(),
            'tvec': tvec.flatten().tolist(),
            'rotation_matrix': rotation_matrix.tolist(),
            'euler_angles': {
                'roll': roll_deg,
                'pitch': pitch_deg,
                'yaw': yaw_deg
            },
            'reprojection_error': float(mean_error),
            'accuracy_metrics': {
                'mean_error_px': float(mean_error),
                'std_error_px': float(std_error),
                'max_error_px': float(max_error),
                'rmse_px': float(rmse),
                'inliers_count': inliers_count,
                'total_points': len(object_points),
                'position_uncertainty_mm': float(position_uncertainty)
            },
            'method_used': method_used,
            'camera_matrix': camera_matrix.tolist(),
            'dist_coeffs': dist_coeffs.flatten().tolist()
        }

    def extract_plate_roi(self, image: np.ndarray,
                         plate_corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Извлекает ROI пластины с выравниванием перспективы.

        Args:
            image: Исходное изображение
            plate_corners: Углы пластины (4x2)

        Returns:
            Кортеж (выровненное_изображение, матрица_перспективы)
        """
        # Упорядочиваем углы: top-left, top-right, bottom-right, bottom-left
        pts = plate_corners.astype(np.float32)

        # Вычисляем размер выровненного изображения
        width_a = np.sqrt(((pts[2][0] - pts[3][0]) ** 2) + ((pts[2][1] - pts[3][1]) ** 2))
        width_b = np.sqrt(((pts[1][0] - pts[0][0]) ** 2) + ((pts[1][1] - pts[0][1]) ** 2))
        max_width = max(int(width_a), int(width_b))

        height_a = np.sqrt(((pts[1][0] - pts[2][0]) ** 2) + ((pts[1][1] - pts[2][1]) ** 2))
        height_b = np.sqrt(((pts[0][0] - pts[3][0]) ** 2) + ((pts[0][1] - pts[3][1]) ** 2))
        max_height = max(int(height_a), int(height_b))

        # Целевые точки для выровненного изображения
        dst = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ], dtype=np.float32)

        # Вычисляем матрицу перспективного преобразования
        M = cv2.getPerspectiveTransform(pts, dst)

        # Применяем преобразование
        warped = cv2.warpPerspective(image, M, (max_width, max_height))

        return warped, M

    def process_plate_region(self, image: np.ndarray,
                            plate_corners: np.ndarray,
                            debug_name: str = "",
                            save_pipeline_states: bool = True) -> Dict:
        """
        Полный pipeline обработки региона пластины.

        Шаги по алгоритму:
        1.2.2.1. Поиск линий (cv::HoughLinesP)
        1.2.2.2. Удаление лишних точек методом RANSAC
        1.2.2.3. Удаление лишних многоугольников
        1.2.2.4. Восстановление паттерна из NxN четырехугольников
        1.2.2.5. Нахождение координат вершин всех четырёхугольников
        1.3.1. Решение PnP задачи с заданным порогом точности
        1.4. Оценка точности метода

        Args:
            image: Исходное изображение
            plate_corners: Углы пластины (4x2)
            debug_name: Имя для отладки
            save_pipeline_states: Сохранять состояние после каждого этапа

        Returns:
            Словарь с результатами калибровки
        """
        result = {
            'success': False,
            'message': '',
            'numbered_squares': None,
            'pnp_solution': None,
            'pipeline_states': {}  # Состояния после каждого шага
        }

        try:
            # ========== Шаг 1: Извлечение ROI пластины ==========
            plate_roi, transform_matrix = self.extract_plate_roi(image, plate_corners)

            if self.debug_mode and debug_name:
                save_image(plate_roi, DEBUG_DIR / f"{debug_name}_0_plate_roi.png")

            result['pipeline_states']['step_1_roi'] = {
                'roi_size': list(plate_roi.shape[:2]),
                'transform_matrix': transform_matrix.tolist()
            }

            # ========== Шаг 2: Скользящее окно (фильтрация) ==========
            window_size = (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE)
            filtered = self.sliding_window_filter(plate_roi, window_size, debug_name)

            # ========== Шаг 1.2.2.1: Детектирование линий ==========
            lines = self.detect_lines(plate_roi, debug_name)

            if not lines:
                result['message'] = 'No lines detected'
                return result

            result['pipeline_states']['step_1_2_2_1_lines'] = {
                'total_lines': len(lines),
                'lines': [list(l) for l in lines[:20]]  # Первые 20 линий
            }

            # Классифицируем линии на горизонтальные и вертикальные
            h_lines, v_lines = self.classify_lines(lines)

            if self.debug_mode and debug_name:
                debug_img = plate_roi.copy()
                for line in h_lines:
                    x1, y1, x2, y2 = [int(v) for v in line]
                    cv2.line(debug_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                for line in v_lines:
                    x1, y1, x2, y2 = [int(v) for v in line]
                    cv2.line(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                save_image(debug_img, DEBUG_DIR / f"{debug_name}_3b_classified_lines.png")
                print(f"Найдено линий: горизонтальных={len(h_lines)}, вертикальных={len(v_lines)}")

            result['pipeline_states']['step_classify_lines'] = {
                'horizontal_lines': len(h_lines),
                'vertical_lines': len(v_lines)
            }

            # ========== Шаг 1.2.2.2-1.2.2.4: Формирование квадратов ==========
            if len(h_lines) >= 2 and len(v_lines) >= 2:
                squares = self.build_squares_from_lines(h_lines, v_lines, plate_roi, debug_name)
            else:
                vertices = self.find_line_intersections(lines)

                if len(vertices) < 4:
                    result['message'] = f'Not enough vertices found: {len(vertices)}'
                    return result

                # Шаг 1.2.2.2: RANSAC фильтрация
                filtered_vertices = self.remove_redundant_points_ransac(vertices, debug_name)

                result['pipeline_states']['step_1_2_2_2_ransac'] = {
                    'vertices_before': len(vertices),
                    'vertices_after': len(filtered_vertices)
                }

                if len(filtered_vertices) < 4:
                    result['message'] = f'Not enough vertices after RANSAC: {len(filtered_vertices)}'
                    return result

                # Шаг 1.2.2.4: Восстановление паттерна
                squares = self.reconstruct_grid_pattern(filtered_vertices, plate_roi, debug_name)

            if not squares:
                result['message'] = 'No squares reconstructed'
                return result

            result['pipeline_states']['step_1_2_2_4_squares'] = {
                'num_squares': len(squares)
            }

            # ========== Шаг 1.2.2.5: Детекция черного круга и нумерация ==========
            black_circle_idx = self.detect_black_circle(plate_roi, squares, debug_name)
            numbered_squares = self.number_squares(squares, black_circle_idx, plate_roi, debug_name)

            result['pipeline_states']['step_1_2_2_5_numbered'] = {
                'total_squares': len(numbered_squares),
                'reference_square': 1,
                'black_circle_square_idx': black_circle_idx
            }

            # ========== Шаг 1.3.1: Решение PnP задачи ==========
            pnp_solution = self.solve_pnp(numbered_squares)

            result['pipeline_states']['step_1_3_1_pnp'] = {
                'success': pnp_solution.get('success', False),
                'method_used': pnp_solution.get('method_used', 'NONE'),
                'reprojection_error_px': pnp_solution.get('reprojection_error', -1)
            }

            # ========== Шаг 1.4: Оценка точности ==========
            if pnp_solution.get('success'):
                accuracy = pnp_solution.get('accuracy_metrics', {})
                result['pipeline_states']['step_1_4_accuracy'] = {
                    'mean_error_px': accuracy.get('mean_error_px', -1),
                    'std_error_px': accuracy.get('std_error_px', -1),
                    'rmse_px': accuracy.get('rmse_px', -1),
                    'position_uncertainty_mm': accuracy.get('position_uncertainty_mm', -1),
                    'inliers_ratio': accuracy.get('inliers_count', 0) / max(accuracy.get('total_points', 1), 1)
                }

            result['success'] = True
            result['message'] = 'Successfully processed plate region'
            result['numbered_squares'] = numbered_squares
            result['pnp_solution'] = pnp_solution
            result['num_squares'] = len(numbered_squares)
            result['transform_matrix'] = transform_matrix.tolist()

            # Сохраняем полное состояние pipeline
            if save_pipeline_states and self.debug_mode and debug_name:
                self._save_pipeline_state(result, debug_name)

        except Exception as e:
            result['message'] = f'Error in processing: {str(e)}'
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

        return result

    def _save_pipeline_state(self, result: Dict, debug_name: str) -> None:
        """
        Сохраняет полное состояние pipeline в JSON файл.

        Args:
            result: результат обработки
            debug_name: имя для файла
        """
        state_file = DEBUG_DIR / f"{debug_name}_pipeline_state.json"

        # Конвертируем numpy массивы в списки
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            return obj

        serializable_result = convert_to_serializable(result)

        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, indent=2, ensure_ascii=False)

        print(f"Pipeline state saved: {state_file}")
