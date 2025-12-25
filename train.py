"""
Скрипт для обучения модели детектирования калибровочной пластины.
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

from src.config import (
    EPOCHS, BATCH_SIZE, IMAGE_SIZE, LEARNING_RATE,
    PATIENCE, CUSTOM_MODEL_PATH, TRAINING_PARAMS_PATH,
    MODELS_DIR
)
from src.data_loader import PlateDataset
from src.model import PlateDetector


def train_model(epochs: int = EPOCHS,
                batch_size: int = BATCH_SIZE,
                image_size: int = IMAGE_SIZE,
                learning_rate: float = LEARNING_RATE,
                patience: int = PATIENCE,
                force_retrain: bool = False):
    """
    Обучает модель детектирования калибровочной пластины.

    Процесс обучения:
    1. Загрузка и подготовка датасета в формате YOLO
    2. Инициализация модели YOLOv8
    3. Обучение с аугментацией данных
    4. Сохранение обученной модели и параметров
    5. Валидация на тестовом наборе

    Args:
        epochs: Количество эпох обучения
        batch_size: Размер батча
        image_size: Размер входного изображения
        learning_rate: Скорость обучения
        patience: Early stopping patience
        force_retrain: Переобучить даже если модель существует
    """
    print("=" * 80)
    print("ОБУЧЕНИЕ МОДЕЛИ ДЕТЕКТИРОВАНИЯ КАЛИБРОВОЧНОЙ ПЛАСТИНЫ")
    print("=" * 80)
    print()

    # Проверяем, существует ли уже обученная модель
    if CUSTOM_MODEL_PATH.exists() and not force_retrain:
        print(f"Обученная модель уже существует: {CUSTOM_MODEL_PATH}")
        print("Используйте --force для переобучения")
        return

    # Шаг 1: Подготовка датасета
    print("Шаг 1: Подготовка датасета...")
    print("-" * 80)

    dataset = PlateDataset()

    if len(dataset) == 0:
        print("ОШИБКА: Датасет пуст!")
        print("Убедитесь, что:")
        print(f"  1. Изображения находятся в: {dataset.images_dir}")
        print(f"  2. Маски находятся в: {dataset.masks_dir}")
        print("  3. Имена файлов изображений и масок совпадают")
        return

    print(f"Найдено {len(dataset)} пар изображение-маска")

    # Подготавливаем датасет в формате YOLO
    dataset_info = dataset.prepare_yolo_format()

    print(f"\nДатасет подготовлен:")
    print(f"  Обучающих примеров: {dataset_info['train_samples']}")
    print(f"  Валидационных примеров: {dataset_info['val_samples']}")
    print(f"  Конфигурация: {dataset_info['yaml_path']}")
    print()

    # Шаг 2: Инициализация модели
    print("Шаг 2: Инициализация модели...")
    print("-" * 80)

    detector = PlateDetector()
    print(f"Информация о модели: {detector.get_model_info()}")
    print()

    # Шаг 3: Обучение модели
    print("Шаг 3: Обучение модели...")
    print("-" * 80)

    start_time = datetime.now()

    training_results = detector.train(
        data_yaml=dataset_info['yaml_path'],
        epochs=epochs,
        batch_size=batch_size,
        image_size=image_size,
        learning_rate=learning_rate,
        patience=patience
    )

    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()

    print(f"\nОбучение завершено за {training_time:.2f} секунд")
    print(f"Результаты сохранены в: {training_results['save_dir']}")
    print()

    # Шаг 4: Валидация модели
    print("Шаг 4: Валидация модели...")
    print("-" * 80)

    metrics = detector.validate(dataset_info['yaml_path'])

    print("\nМетрики валидации:")
    print(f"  mAP@0.5: {metrics['mAP_50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP_50_95']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print()

    # Шаг 5: Сохранение параметров обучения
    print("Шаг 5: Сохранение параметров...")
    print("-" * 80)

    training_params = {
        'model_path': str(CUSTOM_MODEL_PATH),
        'training_date': datetime.now().isoformat(),
        'training_time_seconds': training_time,
        'hyperparameters': {
            'epochs': epochs,
            'batch_size': batch_size,
            'image_size': image_size,
            'learning_rate': learning_rate,
            'patience': patience
        },
        'dataset_info': {
            'train_samples': dataset_info['train_samples'],
            'val_samples': dataset_info['val_samples'],
            'total_samples': dataset_info['total_samples']
        },
        'metrics': metrics,
        'training_results': training_results
    }

    with open(TRAINING_PARAMS_PATH, 'w', encoding='utf-8') as f:
        json.dump(training_params, f, indent=2, ensure_ascii=False)

    print(f"Параметры сохранены в: {TRAINING_PARAMS_PATH}")
    print()

    print("=" * 80)
    print("ОБУЧЕНИЕ УСПЕШНО ЗАВЕРШЕНО!")
    print("=" * 80)
    print(f"Обученная модель: {CUSTOM_MODEL_PATH}")
    print(f"Параметры обучения: {TRAINING_PARAMS_PATH}")
    print()
    print("Теперь можно запустить детектирование командой:")
    print("  python detect.py --input images/ --output output/")
    print("=" * 80)


def main():
    """Главная функция скрипта обучения."""
    parser = argparse.ArgumentParser(
        description='Обучение модели детектирования калибровочной пластины'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=EPOCHS,
        help=f'Количество эпох обучения (default: {EPOCHS})'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=BATCH_SIZE,
        help=f'Размер батча (default: {BATCH_SIZE})'
    )

    parser.add_argument(
        '--image-size',
        type=int,
        default=IMAGE_SIZE,
        help=f'Размер изображения (default: {IMAGE_SIZE})'
    )

    parser.add_argument(
        '--learning-rate',
        type=float,
        default=LEARNING_RATE,
        help=f'Скорость обучения (default: {LEARNING_RATE})'
    )

    parser.add_argument(
        '--patience',
        type=int,
        default=PATIENCE,
        help=f'Early stopping patience (default: {PATIENCE})'
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='Переобучить модель, даже если она уже существует'
    )

    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        force_retrain=args.force
    )


if __name__ == '__main__':
    main()
