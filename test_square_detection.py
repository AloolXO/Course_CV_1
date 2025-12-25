"""
Тестовый скрипт для отладки детектирования квадратов.
"""

import cv2
import numpy as np
from pathlib import Path
from src.utils import load_image, save_image, load_json
from src.square_detector import SquareDetector

# Загружаем изображение и результат детектирования
image_path = Path("images/2025-11-05_12_17_46_104.png")
detection_json = Path("output/2025-11-05_12_17_46_104.json")

print("Загрузка изображения...")
image = load_image(image_path)
print(f"Размер изображения: {image.shape}")

print("\nЗагрузка результата детектирования...")
detection_data = load_json(detection_json)
print(f"Успех детектирования: {detection_data['success']}")
print(f"Углы пластины: {detection_data['corners']}")

plate_corners = np.array(detection_data['corners'])

# Создаем детектор
detector = SquareDetector(grid_size=6, debug_mode=True)

# Извлекаем ROI
print("\nИзвлечение ROI пластины...")
plate_roi, transform = detector.extract_plate_roi(image, plate_corners)
print(f"Размер ROI: {plate_roi.shape}")

# Сохраняем ROI
save_image(plate_roi, Path("debug/test_plate_roi.png"))
print("ROI сохранен в debug/test_plate_roi.png")

# Применяем скользящее окно
print("\nПрименение скользящего окна...")
filtered = detector.sliding_window_filter(plate_roi, (5, 5), "test")
print(f"Фильтрованное изображение: {filtered.shape}")

# Пробуем детектировать линии на исходном ROI
print("\nДетектирование линий на исходном ROI...")
gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY) if len(plate_roi.shape) == 3 else plate_roi.copy()

# Пробуем разные методы
print("\n1. Простой Canny:")
edges1 = cv2.Canny(gray, 50, 150)
lines1 = cv2.HoughLinesP(edges1, 1, np.pi/180, 20, minLineLength=15, maxLineGap=20)
print(f"  Найдено линий: {len(lines1) if lines1 is not None else 0}")
save_image(edges1, Path("debug/test_edges_simple.png"))

print("\n2. Адаптивный порог + Canny:")
binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
edges2 = cv2.Canny(binary, 50, 150)
lines2 = cv2.HoughLinesP(edges2, 1, np.pi/180, 20, minLineLength=15, maxLineGap=20)
print(f"  Найдено линий: {len(lines2) if lines2 is not None else 0}")
save_image(edges2, Path("debug/test_edges_adaptive.png"))

print("\n3. Морфология + Canny:")
kernel = np.ones((3,3), np.uint8)
morph = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
edges3 = cv2.Canny(morph, 50, 150)
lines3 = cv2.HoughLinesP(edges3, 1, np.pi/180, 20, minLineLength=15, maxLineGap=20)
print(f"  Найдено линий: {len(lines3) if lines3 is not None else 0}")
save_image(edges3, Path("debug/test_edges_morph.png"))

# Визуализируем линии
if lines2 is not None and len(lines2) > 0:
    print(f"\nВизуализация {len(lines2)} линий...")
    vis = plate_roi.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for line in lines2:
        x1, y1, x2, y2 = line[0]
        cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    save_image(vis, Path("debug/test_lines_visualized.png"))
    print("Линии сохранены в debug/test_lines_visualized.png")

print("\nТест завершен!")
