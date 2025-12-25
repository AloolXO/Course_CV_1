"""
Конфигурация параметров для детектирования калибровочной пластины.
"""

import os
from pathlib import Path

# Пути к директориям
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_IMAGES_DIR = DATASET_DIR / "images"
DATASET_MASKS_DIR = DATASET_DIR / "masks"
IMAGES_DIR = PROJECT_ROOT / "images"
OUTPUT_DIR = PROJECT_ROOT / "output"
DEBUG_DIR = PROJECT_ROOT / "debug"
MODELS_DIR = PROJECT_ROOT / "models"

# Параметры пластины
PLATE_SIZE_PIXELS = 314  # Примерный размер пластины в пикселях (313-315)
PLATE_SIZE_TOLERANCE = 2  # Допуск в пикселях

# Параметры модели YOLO
MODEL_NAME = "yolov8n-seg.pt"  # Nano модель для быстрой работы
CUSTOM_MODEL_PATH = MODELS_DIR / "plate_detector.pt"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.yaml"
TRAINING_PARAMS_PATH = MODELS_DIR / "training_params.json"

# Параметры обучения
EPOCHS = 100
BATCH_SIZE = 8
IMAGE_SIZE = 640
LEARNING_RATE = 0.001
PATIENCE = 20  # Early stopping patience
TRAIN_VAL_SPLIT = 0.8  # 80% обучение, 20% валидация

# Параметры предобработки
SLIDING_WINDOW_SIZE = (PLATE_SIZE_PIXELS, PLATE_SIZE_PIXELS)
BLUR_KERNEL_SIZE = 5
GAUSSIAN_SIGMA = 1.5
FILTER_OFFSET = -128  # Для формулы: blur(source) - source + offset

# Параметры детектирования контуров
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150
MIN_CONTOUR_AREA = 1000
MAX_CONTOUR_AREA = 200000
APPROX_EPSILON_FACTOR = 0.02  # Для аппроксимации полигонов

# Параметры Hough Transform
HOUGH_THRESHOLD = 100
HOUGH_MIN_LINE_LENGTH = 50
HOUGH_MAX_LINE_GAP = 10

# Параметры RANSAC
RANSAC_ITERATIONS = 1000
RANSAC_THRESHOLD = 5.0  # Порог расстояния для инliers
RANSAC_MIN_SAMPLES = 4

# Параметры реконструкции паттерна
PATTERN_GRID_SIZE = 6  # NxN квадратов (например, 6x6)
MIN_QUADRILATERAL_VERTICES = 4
ANGLE_TOLERANCE = 15  # Допуск угла в градусах для определения прямоугольности

# Параметры выходных данных
JSON_OUTPUT_INDENT = 2
SAVE_DEBUG_IMAGES = True
DEBUG_IMAGE_QUALITY = 95

# Параметры детекции
CONFIDENCE_THRESHOLD = 0.25  # Минимальная уверенность модели
IOU_THRESHOLD = 0.45  # Порог IoU для NMS

# Создание директорий если не существуют
for directory in [DATASET_IMAGES_DIR, DATASET_MASKS_DIR, IMAGES_DIR,
                  OUTPUT_DIR, DEBUG_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def get_config():
    """Возвращает словарь с конфигурацией."""
    return {
        'plate_size': PLATE_SIZE_PIXELS,
        'plate_tolerance': PLATE_SIZE_TOLERANCE,
        'model_name': MODEL_NAME,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'image_size': IMAGE_SIZE,
        'learning_rate': LEARNING_RATE,
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'iou_threshold': IOU_THRESHOLD,
        'pattern_grid_size': PATTERN_GRID_SIZE,
        'ransac_iterations': RANSAC_ITERATIONS,
        'ransac_threshold': RANSAC_THRESHOLD,
    }
