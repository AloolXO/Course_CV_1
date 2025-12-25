"""
Модуль для точного решения PnP задачи и оценки точности метода.

PnP (Perspective-n-Point) задача:
Определение положения и ориентации объекта в 3D пространстве
по известным 2D проекциям точек объекта на изображении.

Математика:
s * [u, v, 1]^T = K * [R|t] * [X, Y, Z, 1]^T

Где:
- s: масштабный коэффициент
- [u, v]: координаты точки на изображении
- K: матрица камеры (intrinsic parameters)
- R: матрица поворота 3x3
- t: вектор смещения 3x1
- [X, Y, Z]: 3D координаты точки объекта

Методы решения:
1. SOLVEPNP_ITERATIVE - итеративный метод (LM)
2. SOLVEPNP_P3P - для 4 точек
3. SOLVEPNP_EPNP - эффективный PnP
4. SOLVEPNP_IPPE - для планарных объектов
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class PnPResult:
    """Результат решения PnP задачи."""
    success: bool
    rvec: np.ndarray          # Вектор поворота (Rodrigues)
    tvec: np.ndarray          # Вектор смещения
    rotation_matrix: np.ndarray  # Матрица поворота 3x3
    euler_angles: Dict[str, float]  # Углы Эйлера (deg)
    reprojection_error: float     # Ошибка репроекции (px)
    inliers_count: int            # Количество inliers
    method_used: str              # Использованный метод


@dataclass
class AccuracyMetrics:
    """Метрики точности метода."""
    mean_reprojection_error: float  # Средняя ошибка репроекции (px)
    std_reprojection_error: float   # СКО ошибки репроекции
    max_reprojection_error: float   # Максимальная ошибка
    rmse: float                     # Root Mean Square Error
    position_uncertainty: Dict[str, float]  # Неопределенность позиции (mm)
    orientation_uncertainty: Dict[str, float]  # Неопределенность ориентации (deg)


class PnPSolver:
    """
    Класс для точного решения PnP задачи с оценкой точности.

    Реализует:
    1. Решение PnP с различными методами
    2. Итеративное уточнение решения
    3. Оценку ошибки репроекции
    4. Расчет неопределенности результата
    """

    def __init__(self, camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None,
                 reprojection_threshold: float = 3.0):
        """
        Инициализация солвера.

        Args:
            camera_matrix: Матрица камеры 3x3
            dist_coeffs: Коэффициенты дисторсии
            reprojection_threshold: Порог ошибки репроекции (px)
        """
        self.reprojection_threshold = reprojection_threshold

        # Матрица камеры по умолчанию
        if camera_matrix is None:
            # Типичные параметры для камеры 1280x1024
            fx = fy = 800.0  # фокусное расстояние (px)
            cx, cy = 640.0, 512.0  # главная точка
            self.camera_matrix = np.array([
                [fx, 0,  cx],
                [0,  fy, cy],
                [0,  0,  1]
            ], dtype=np.float64)
        else:
            self.camera_matrix = camera_matrix.astype(np.float64)

        # Коэффициенты дисторсии
        if dist_coeffs is None:
            self.dist_coeffs = np.zeros(5, dtype=np.float64)
        else:
            self.dist_coeffs = dist_coeffs.astype(np.float64)

    def solve(self, object_points: np.ndarray,
              image_points: np.ndarray,
              use_ransac: bool = True) -> PnPResult:
        """
        Решает PnP задачу.

        Args:
            object_points: 3D точки объекта (Nx3)
            image_points: 2D точки на изображении (Nx2)
            use_ransac: Использовать RANSAC для робастности

        Returns:
            PnPResult с результатами
        """
        object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)

        n_points = len(object_points)

        if n_points < 4:
            return PnPResult(
                success=False,
                rvec=np.zeros(3),
                tvec=np.zeros(3),
                rotation_matrix=np.eye(3),
                euler_angles={'roll': 0, 'pitch': 0, 'yaw': 0},
                reprojection_error=float('inf'),
                inliers_count=0,
                method_used='NONE'
            )

        # Выбираем метод в зависимости от количества точек
        if use_ransac and n_points >= 6:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                iterationsCount=200,
                reprojectionError=self.reprojection_threshold,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            method_used = 'SOLVEPNP_RANSAC'
            inliers_count = len(inliers) if inliers is not None else 0
        else:
            # Для планарного объекта используем IPPE
            if self._is_planar(object_points):
                method = cv2.SOLVEPNP_IPPE
                method_used = 'SOLVEPNP_IPPE'
            elif n_points == 4:
                method = cv2.SOLVEPNP_P3P
                method_used = 'SOLVEPNP_P3P'
            else:
                method = cv2.SOLVEPNP_ITERATIVE
                method_used = 'SOLVEPNP_ITERATIVE'

            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=method
            )
            inliers_count = n_points if success else 0

        if not success:
            return PnPResult(
                success=False,
                rvec=np.zeros(3),
                tvec=np.zeros(3),
                rotation_matrix=np.eye(3),
                euler_angles={'roll': 0, 'pitch': 0, 'yaw': 0},
                reprojection_error=float('inf'),
                inliers_count=0,
                method_used=method_used
            )

        # Уточнение решения методом Левенберга-Марквардта
        rvec, tvec = cv2.solvePnPRefineLM(
            object_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            rvec,
            tvec
        )

        # Вычисляем матрицу поворота
        rotation_matrix, _ = cv2.Rodrigues(rvec)

        # Вычисляем углы Эйлера
        euler_angles = self._rotation_matrix_to_euler(rotation_matrix)

        # Вычисляем ошибку репроекции
        reprojection_error = self._compute_reprojection_error(
            object_points, image_points, rvec, tvec
        )

        return PnPResult(
            success=True,
            rvec=rvec.flatten(),
            tvec=tvec.flatten(),
            rotation_matrix=rotation_matrix,
            euler_angles={
                'roll': float(np.degrees(euler_angles[0])),
                'pitch': float(np.degrees(euler_angles[1])),
                'yaw': float(np.degrees(euler_angles[2]))
            },
            reprojection_error=reprojection_error,
            inliers_count=inliers_count,
            method_used=method_used
        )

    def solve_with_multiple_methods(self, object_points: np.ndarray,
                                     image_points: np.ndarray) -> Dict[str, PnPResult]:
        """
        Решает PnP несколькими методами для сравнения.

        Args:
            object_points: 3D точки объекта (Nx3)
            image_points: 2D точки на изображении (Nx2)

        Returns:
            Словарь {метод: результат}
        """
        results = {}

        methods = [
            (cv2.SOLVEPNP_ITERATIVE, 'ITERATIVE'),
            (cv2.SOLVEPNP_EPNP, 'EPNP'),
            (cv2.SOLVEPNP_IPPE, 'IPPE'),
        ]

        object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)

        for method_flag, method_name in methods:
            try:
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=method_flag
                )

                if success:
                    rotation_matrix, _ = cv2.Rodrigues(rvec)
                    euler_angles = self._rotation_matrix_to_euler(rotation_matrix)
                    reproj_error = self._compute_reprojection_error(
                        object_points, image_points, rvec, tvec
                    )

                    results[method_name] = PnPResult(
                        success=True,
                        rvec=rvec.flatten(),
                        tvec=tvec.flatten(),
                        rotation_matrix=rotation_matrix,
                        euler_angles={
                            'roll': float(np.degrees(euler_angles[0])),
                            'pitch': float(np.degrees(euler_angles[1])),
                            'yaw': float(np.degrees(euler_angles[2]))
                        },
                        reprojection_error=reproj_error,
                        inliers_count=len(object_points),
                        method_used=method_name
                    )
            except Exception as e:
                print(f"Метод {method_name} не сработал: {e}")

        return results

    def evaluate_accuracy(self, object_points: np.ndarray,
                         image_points: np.ndarray,
                         pnp_result: PnPResult) -> AccuracyMetrics:
        """
        Оценивает точность метода.

        Метрики:
        1. Ошибка репроекции (среднее, СКО, макс)
        2. RMSE
        3. Неопределенность позиции (через Якобиан)
        4. Неопределенность ориентации

        Args:
            object_points: 3D точки объекта
            image_points: 2D точки на изображении
            pnp_result: Результат PnP

        Returns:
            AccuracyMetrics с метриками точности
        """
        object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)

        # Проецируем точки
        projected, _ = cv2.projectPoints(
            object_points,
            pnp_result.rvec,
            pnp_result.tvec,
            self.camera_matrix,
            self.dist_coeffs
        )
        projected = projected.reshape(-1, 2)

        # Вычисляем ошибки репроекции для каждой точки
        errors = np.linalg.norm(image_points - projected, axis=1)

        mean_error = np.mean(errors)
        std_error = np.std(errors)
        max_error = np.max(errors)
        rmse = np.sqrt(np.mean(errors ** 2))

        # Оценка неопределенности через ковариационную матрицу
        # Используем приближение через Якобиан
        position_uncertainty = self._estimate_position_uncertainty(
            object_points, image_points, pnp_result, std_error
        )

        orientation_uncertainty = self._estimate_orientation_uncertainty(
            std_error
        )

        return AccuracyMetrics(
            mean_reprojection_error=float(mean_error),
            std_reprojection_error=float(std_error),
            max_reprojection_error=float(max_error),
            rmse=float(rmse),
            position_uncertainty=position_uncertainty,
            orientation_uncertainty=orientation_uncertainty
        )

    def _compute_reprojection_error(self, object_points: np.ndarray,
                                     image_points: np.ndarray,
                                     rvec: np.ndarray,
                                     tvec: np.ndarray) -> float:
        """
        Вычисляет среднюю ошибку репроекции.

        Формула:
        E = (1/N) * Σ ||p_i - π(K, R, t, P_i)||

        где π - функция проекции
        """
        projected, _ = cv2.projectPoints(
            object_points,
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs
        )
        projected = projected.reshape(-1, 2)

        errors = np.linalg.norm(image_points - projected, axis=1)
        return float(np.mean(errors))

    def _is_planar(self, points: np.ndarray, threshold: float = 0.01) -> bool:
        """
        Проверяет, являются ли точки планарными.

        Использует SVD для определения:
        если σ_3 << σ_1, σ_2, то точки планарны
        """
        if len(points) < 4:
            return True

        centroid = np.mean(points, axis=0)
        centered = points - centroid

        _, s, _ = np.linalg.svd(centered)

        # Проверяем отношение сингулярных значений
        if s[0] > 0:
            return s[2] / s[0] < threshold

        return True

    def _rotation_matrix_to_euler(self, R: np.ndarray) -> np.ndarray:
        """
        Преобразует матрицу поворота в углы Эйлера (ZYX).

        Формулы:
        roll  = atan2(R[2,1], R[2,2])
        pitch = asin(-R[2,0])
        yaw   = atan2(R[1,0], R[0,0])
        """
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)

        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0

        return np.array([roll, pitch, yaw])

    def _estimate_position_uncertainty(self, object_points: np.ndarray,
                                        image_points: np.ndarray,
                                        pnp_result: PnPResult,
                                        pixel_noise: float) -> Dict[str, float]:
        """
        Оценивает неопределенность позиции.

        Использует линеаризацию и распространение ошибок:
        Σ_pose = (J^T * Σ_pixel^-1 * J)^-1

        где J - Якобиан проекции
        """
        # Упрощенная оценка: неопределенность пропорциональна
        # ошибке репроекции и расстоянию до объекта
        distance = np.linalg.norm(pnp_result.tvec)

        # Коэффициент: ~1mm неопределенности на 1px ошибки на 1м расстояния
        scale = distance / 1000.0 * pixel_noise

        return {
            'x_mm': float(scale),
            'y_mm': float(scale),
            'z_mm': float(scale * 2)  # Z обычно менее точен
        }

    def _estimate_orientation_uncertainty(self, pixel_noise: float) -> Dict[str, float]:
        """
        Оценивает неопределенность ориентации.

        Приближенная формула:
        σ_angle ≈ σ_pixel / f * 180/π

        где f - фокусное расстояние
        """
        focal_length = self.camera_matrix[0, 0]

        # Неопределенность в градусах
        angle_uncertainty = np.degrees(pixel_noise / focal_length)

        return {
            'roll_deg': float(angle_uncertainty),
            'pitch_deg': float(angle_uncertainty),
            'yaw_deg': float(angle_uncertainty)
        }

    def build_object_points_grid(self, grid_size: Tuple[int, int],
                                  square_size_mm: float,
                                  origin_offset: Tuple[float, float, float] = (0, 0, 0)) -> np.ndarray:
        """
        Создает 3D координаты точек для сетки квадратов.

        Args:
            grid_size: (rows, cols) - размер сетки
            square_size_mm: размер квадрата в мм
            origin_offset: смещение начала координат

        Returns:
            Массив 3D точек (N x 3)
        """
        rows, cols = grid_size
        points = []

        for i in range(rows + 1):
            for j in range(cols + 1):
                x = j * square_size_mm + origin_offset[0]
                y = i * square_size_mm + origin_offset[1]
                z = origin_offset[2]
                points.append([x, y, z])

        return np.array(points, dtype=np.float64)


def save_pnp_result(result: PnPResult, metrics: AccuracyMetrics,
                    output_path: Path, step_name: str) -> None:
    """
    Сохраняет результат PnP и метрики в JSON.

    Args:
        result: результат PnP
        metrics: метрики точности
        output_path: путь для сохранения
        step_name: название шага
    """
    data = {
        'step': step_name,
        'pnp_result': {
            'success': result.success,
            'rvec': result.rvec.tolist(),
            'tvec': result.tvec.tolist(),
            'rotation_matrix': result.rotation_matrix.tolist(),
            'euler_angles': result.euler_angles,
            'reprojection_error_px': result.reprojection_error,
            'inliers_count': result.inliers_count,
            'method_used': result.method_used
        },
        'accuracy_metrics': {
            'mean_reprojection_error_px': metrics.mean_reprojection_error,
            'std_reprojection_error_px': metrics.std_reprojection_error,
            'max_reprojection_error_px': metrics.max_reprojection_error,
            'rmse_px': metrics.rmse,
            'position_uncertainty_mm': metrics.position_uncertainty,
            'orientation_uncertainty_deg': metrics.orientation_uncertainty
        }
    }

    filepath = output_path / f"pnp_result_{step_name}.json"
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"PnP результат сохранен: {filepath}")
