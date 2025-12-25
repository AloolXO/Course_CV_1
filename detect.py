"""
Скрипт для детектирования калибровочной пластины на изображениях.
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import json

from src.config import (
    IMAGES_DIR, OUTPUT_DIR, DEBUG_DIR, CUSTOM_MODEL_PATH,
    SAVE_DEBUG_IMAGES, JSON_OUTPUT_INDENT
)
from src.model import PlateDetector
from src.preprocessing import ImagePreprocessor
from src.postprocessing import PlatePostprocessor
from src.utils import (
    load_image, save_image, save_json, draw_corners,
    draw_polygon, check_model_exists
)


class PlateDetectionPipeline:
    """Полный pipeline детектирования калибровочной пластины."""

    def __init__(self, model_path: Path = CUSTOM_MODEL_PATH,
                 debug_mode: bool = True):
        """
        Инициализация pipeline.

        Args:
            model_path: Путь к обученной модели
            debug_mode: Режим отладки (сохранение промежуточных изображений)
        """
        self.debug_mode = debug_mode

        # Инициализируем компоненты
        self.detector = PlateDetector(model_path=model_path)
        self.preprocessor = ImagePreprocessor(debug_mode=debug_mode)
        self.postprocessor = PlatePostprocessor(debug_mode=debug_mode)

        print(f"Pipeline инициализирован")
        print(f"  Модель: {model_path if check_model_exists(model_path) else 'pretrained'}")
        print(f"  Режим отладки: {debug_mode}")

    def process_image(self, image_path: Path) -> dict:
        """
        Обрабатывает одно изображение.

        Алгоритм:
        1. Загрузка изображения
        2. Предобработка (уменьшение бликов, улучшение контраста)
        3. Детектирование с помощью YOLO
        4. Постобработка (извлечение точных координат углов)
        5. Сохранение результатов

        Args:
            image_path: Путь к изображению

        Returns:
            Словарь с результатами детектирования
        """
        debug_name = image_path.stem

        # Шаг 1: Загрузка изображения
        image = load_image(image_path)
        h, w = image.shape[:2]

        result = {
            'image_name': image_path.name,
            'image_path': str(image_path),
            'image_size': {'width': w, 'height': h},
            'timestamp': datetime.now().isoformat(),
            'success': False,
            'corners': None,
            'confidence': 0.0,
            'message': ''
        }

        try:
            # Шаг 2: Предобработка
            if self.debug_mode:
                preprocessed, filtered = self.preprocessor.preprocess_pipeline(
                    image, debug_name=debug_name, reduce_glare_flag=True
                )
            else:
                preprocessed, filtered = image.copy(), image.copy()

            # Шаг 3: Детектирование с YOLO
            detections = self.detector.predict(image, return_masks=True)

            if not detections:
                result['message'] = 'No plate detected'
                return result

            # Берем детекцию с наибольшей уверенностью
            best_detection = max(detections, key=lambda x: x['confidence'])
            result['confidence'] = best_detection['confidence']

            # Шаг 4: Постобработка для извлечения углов
            if 'mask' in best_detection:
                mask = best_detection['mask']

                # Извлекаем точные координаты углов
                postprocess_result = self.postprocessor.process_detected_region(
                    image, mask, debug_name=debug_name
                )

                if postprocess_result['success']:
                    result['corners'] = postprocess_result['corners']
                    result['success'] = True
                    result['message'] = 'Successfully detected plate and extracted corners'
                else:
                    result['message'] = postprocess_result['message']
            else:
                # Если нет маски, используем bounding box
                bbox = best_detection['bbox']
                x1, y1, x2, y2 = bbox

                # Создаем углы из bounding box
                corners = [
                    [x1, y1],  # top-left
                    [x2, y1],  # top-right
                    [x2, y2],  # bottom-right
                    [x1, y2]   # bottom-left
                ]

                result['corners'] = corners
                result['success'] = True
                result['message'] = 'Detected plate using bounding box'

        except Exception as e:
            result['message'] = f'Error processing image: {str(e)}'
            print(f"Ошибка при обработке {image_path.name}: {e}")

        return result

    def visualize_result(self, image_path: Path, result: dict,
                        output_path: Path):
        """
        Визуализирует результат детектирования.

        Args:
            image_path: Путь к исходному изображению
            result: Результат детектирования
            output_path: Путь для сохранения визуализации
        """
        image = load_image(image_path)

        if result['success'] and result['corners'] is not None:
            corners = np.array(result['corners'])

            # Рисуем углы
            image = draw_corners(image, corners, color=(0, 255, 0), radius=8)

            # Рисуем контур пластины
            image = draw_polygon(image, corners, color=(0, 255, 0), thickness=3)

            # Добавляем текст с уверенностью
            confidence_text = f"Confidence: {result['confidence']:.2f}"
            cv2.putText(image, confidence_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        else:
            # Рисуем сообщение об ошибке
            cv2.putText(image, result['message'], (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        save_image(image, output_path)

    def process_directory(self, input_dir: Path, output_dir: Path) -> dict:
        """
        Обрабатывает все изображения в директории.

        Args:
            input_dir: Директория с входными изображениями
            output_dir: Директория для сохранения результатов

        Returns:
            Словарь со статистикой обработки
        """
        # Находим все PNG изображения
        image_files = sorted(input_dir.glob("*.png"))

        if not image_files:
            print(f"Не найдено PNG изображений в {input_dir}")
            return {'total': 0, 'success': 0, 'failed': 0}

        print(f"\nНайдено {len(image_files)} изображений для обработки")
        print("=" * 80)

        results_list = []
        stats = {'total': len(image_files), 'success': 0, 'failed': 0}

        # Обрабатываем каждое изображение
        for image_path in tqdm(image_files, desc="Обработка изображений"):
            # Детектируем пластину
            result = self.process_image(image_path)
            results_list.append(result)

            # Обновляем статистику
            if result['success']:
                stats['success'] += 1
            else:
                stats['failed'] += 1

            # Визуализируем результат
            output_path = output_dir / image_path.name
            self.visualize_result(image_path, result, output_path)

            # Сохраняем JSON для каждого изображения
            json_path = output_dir / f"{image_path.stem}.json"
            save_json(result, json_path, indent=JSON_OUTPUT_INDENT)

        # Сохраняем общий отчет
        summary = {
            'statistics': stats,
            'processing_date': datetime.now().isoformat(),
            'results': results_list
        }

        summary_path = output_dir / "detection_summary.json"
        save_json(summary, summary_path, indent=JSON_OUTPUT_INDENT)

        print("\n" + "=" * 80)
        print("ОБРАБОТКА ЗАВЕРШЕНА")
        print("=" * 80)
        print(f"Всего изображений: {stats['total']}")
        print(f"Успешно обработано: {stats['success']}")
        print(f"Не удалось обработать: {stats['failed']}")
        print(f"Результаты сохранены в: {output_dir}")
        print(f"Общий отчет: {summary_path}")

        if self.debug_mode:
            print(f"Отладочные изображения: {DEBUG_DIR}")

        return stats


def detect(input_path: str, output_path: str, model_path: str = None,
          debug: bool = True):
    """
    Выполняет детектирование калибровочной пластины.

    Args:
        input_path: Путь к изображению или директории
        output_path: Путь для сохранения результатов
        model_path: Путь к модели (если None, используется default)
        debug: Режим отладки
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Проверяем существование обученной модели
    if model_path:
        model_path = Path(model_path)
    else:
        model_path = CUSTOM_MODEL_PATH

    if not check_model_exists(model_path):
        print("=" * 80)
        print("ВНИМАНИЕ: Обученная модель не найдена!")
        print("=" * 80)
        print(f"Ожидаемый путь к модели: {model_path}")
        print()
        print("Будет использована предобученная модель YOLO.")
        print("Для лучшей точности сначала обучите модель:")
        print("  python train.py")
        print("=" * 80)
        print()

    # Создаем pipeline
    pipeline = PlateDetectionPipeline(model_path=model_path, debug_mode=debug)

    # Создаем выходную директорию
    output_path.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        # Обрабатываем одно изображение
        print(f"Обработка изображения: {input_path}")
        result = pipeline.process_image(input_path)

        # Визуализируем
        output_image_path = output_path / input_path.name
        pipeline.visualize_result(input_path, result, output_image_path)

        # Сохраняем JSON
        json_path = output_path / f"{input_path.stem}.json"
        save_json(result, json_path, indent=JSON_OUTPUT_INDENT)

        print(f"\nРезультат: {result['message']}")
        if result['success']:
            print(f"Уверенность: {result['confidence']:.2f}")
            print(f"Углы: {result['corners']}")

    elif input_path.is_dir():
        # Обрабатываем директорию
        pipeline.process_directory(input_path, output_path)

    else:
        print(f"Ошибка: {input_path} не существует")


def main():
    """Главная функция скрипта детектирования."""
    parser = argparse.ArgumentParser(
        description='Детектирование калибровочной пластины на изображениях'
    )

    parser.add_argument(
        '--input',
        type=str,
        default=str(IMAGES_DIR),
        help=f'Путь к изображению или директории (default: {IMAGES_DIR})'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=str(OUTPUT_DIR),
        help=f'Путь для сохранения результатов (default: {OUTPUT_DIR})'
    )

    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help=f'Путь к модели (default: {CUSTOM_MODEL_PATH})'
    )

    parser.add_argument(
        '--no-debug',
        action='store_true',
        help='Отключить сохранение отладочных изображений'
    )

    args = parser.parse_args()

    detect(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        debug=not args.no_debug
    )


if __name__ == '__main__':
    main()
