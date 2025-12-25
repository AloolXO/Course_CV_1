"""
Вспомогательные функции для работы с изображениями и файлами.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


def load_image(image_path: Path) -> np.ndarray:
    """
    Загружает изображение из файла.

    Args:
        image_path: Путь к изображению

    Returns:
        Изображение в формате numpy array (BGR)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Не удалось загрузить изображение: {image_path}")
    return img


def save_image(image: np.ndarray, output_path: Path, quality: int = 95):
    """
    Сохраняет изображение в файл.

    Args:
        image: Изображение в формате numpy array
        output_path: Путь для сохранения
        quality: Качество сжатия (для PNG не влияет)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def save_json(data: Dict, output_path: Path, indent: int = 2):
    """
    Сохраняет данные в JSON файл.

    Args:
        data: Словарь с данными
        output_path: Путь для сохранения
        indent: Отступ для форматирования
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(json_path: Path) -> Dict:
    """
    Загружает данные из JSON файла.

    Args:
        json_path: Путь к JSON файлу

    Returns:
        Словарь с данными
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def draw_corners(image: np.ndarray, corners: List[Tuple[int, int]],
                 color: Tuple[int, int, int] = (0, 255, 0),
                 radius: int = 5, thickness: int = 2) -> np.ndarray:
    """
    Рисует углы на изображении.

    Args:
        image: Исходное изображение
        corners: Список координат углов [(x, y), ...]
        color: Цвет точек (BGR)
        radius: Радиус точек
        thickness: Толщина линии

    Returns:
        Изображение с нарисованными углами
    """
    result = image.copy()
    for i, (x, y) in enumerate(corners):
        cv2.circle(result, (int(x), int(y)), radius, color, thickness)
        cv2.putText(result, str(i), (int(x) + 10, int(y) + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return result


def draw_polygon(image: np.ndarray, points: np.ndarray,
                 color: Tuple[int, int, int] = (255, 0, 0),
                 thickness: int = 2, closed: bool = True) -> np.ndarray:
    """
    Рисует полигон на изображении.

    Args:
        image: Исходное изображение
        points: Точки полигона
        color: Цвет линий (BGR)
        thickness: Толщина линий
        closed: Замкнуть полигон

    Returns:
        Изображение с нарисованным полигоном
    """
    result = image.copy()
    points = points.astype(np.int32)
    cv2.polylines(result, [points], closed, color, thickness)
    return result


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Вычисляет евклидово расстояние между двумя точками.

    Args:
        p1: Первая точка (x, y)
        p2: Вторая точка (x, y)

    Returns:
        Расстояние между точками
    """
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Вычисляет угол между тремя точками (в градусах).

    Args:
        p1: Первая точка
        p2: Вершина угла
        p3: Третья точка

    Returns:
        Угол в градусах
    """
    v1 = p1 - p2
    v2 = p3 - p2

    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(cos_angle)

    return np.degrees(angle)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Упорядочивает точки четырехугольника в порядке:
    верхний левый, верхний правый, нижний правый, нижний левый.

    Args:
        pts: Массив точек (4x2)

    Returns:
        Упорядоченный массив точек
    """
    rect = np.zeros((4, 2), dtype=np.float32)

    # Сумма координат: верхний левый имеет минимальную сумму,
    # нижний правый - максимальную
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Разность координат: верхний правый имеет минимальную разность,
    # нижний левый - максимальную
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def visualize_results(image: np.ndarray, title: str = "Result",
                     save_path: Optional[Path] = None):
    """
    Визуализирует результат обработки.

    Args:
        image: Изображение для визуализации
        title: Заголовок окна
        save_path: Путь для сохранения (опционально)
    """
    plt.figure(figsize=(12, 8))
    if len(image.shape) == 3:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()


def check_model_exists(model_path: Path) -> bool:
    """
    Проверяет существование обученной модели.

    Args:
        model_path: Путь к файлу модели

    Returns:
        True если модель существует
    """
    return model_path.exists() and model_path.is_file()


def create_grid_visualization(images: List[np.ndarray], titles: List[str],
                              rows: int, cols: int,
                              save_path: Optional[Path] = None):
    """
    Создает сетку изображений для визуализации.

    Args:
        images: Список изображений
        titles: Список заголовков
        rows: Количество строк
        cols: Количество столбцов
        save_path: Путь для сохранения
    """
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    for idx, (img, title) in enumerate(zip(images, titles)):
        if idx < len(axes):
            if len(img.shape) == 3:
                axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(title)
            axes[idx].axis('off')

    # Скрыть лишние оси
    for idx in range(len(images), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
