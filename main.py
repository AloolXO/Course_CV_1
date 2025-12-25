"""
Главный скрипт для работы с системой детектирования калибровочной пластины.

Поддерживает режимы:
- train: Обучение модели YOLO
- detect: Детектирование пластины на изображениях
- calibrate: Калибровка камеры (детектирование квадратов, PnP, оценка точности)
- robot: Визуализация робота ABB IRB-1600
- info: Информация о системе

Алгоритм калибровки:
1. Детектирование пластины (YOLO)
2. Детектирование линий (cv::HoughLinesP)
3. Фильтрация точек RANSAC
4. Реконструкция сетки NxN квадратов
5. Нумерация квадратов (черный круг = #1)
6. Решение PnP задачи
7. Оценка точности метода
"""

import argparse
import sys
import numpy as np
from pathlib import Path

from src.config import (
    CUSTOM_MODEL_PATH, TRAINING_PARAMS_PATH, IMAGES_DIR,
    OUTPUT_DIR, DATASET_IMAGES_DIR, DEBUG_DIR, get_config
)
from src.utils import check_model_exists, load_json, save_image
from train import train_model
from detect import detect


def check_system_status():
    """
    Проверяет состояние системы и выводит информацию.
    """
    print("=" * 80)
    print("СИСТЕМА ДЕТЕКТИРОВАНИЯ КАЛИБРОВОЧНОЙ ПЛАСТИНЫ")
    print("=" * 80)
    print()

    # Проверяем наличие обученной модели
    model_exists = check_model_exists(CUSTOM_MODEL_PATH)

    print("Статус системы:")
    print("-" * 80)

    if model_exists:
        print(f"✓ Обученная модель: {CUSTOM_MODEL_PATH}")

        # Пытаемся загрузить параметры обучения
        if TRAINING_PARAMS_PATH.exists():
            try:
                params = load_json(TRAINING_PARAMS_PATH)
                print(f"  Дата обучения: {params.get('training_date', 'N/A')}")
                print(f"  Эпох обучено: {params['hyperparameters']['epochs']}")

                if 'metrics' in params:
                    metrics = params['metrics']
                    print(f"  mAP@0.5: {metrics.get('mAP_50', 0):.4f}")
                    print(f"  Precision: {metrics.get('precision', 0):.4f}")
                    print(f"  Recall: {metrics.get('recall', 0):.4f}")
            except Exception as e:
                print(f"  Не удалось загрузить параметры: {e}")
    else:
        print(f"✗ Обученная модель не найдена: {CUSTOM_MODEL_PATH}")
        print(f"  Будет использована предобученная модель YOLO")

    print()

    # Проверяем наличие датасета
    dataset_exists = DATASET_IMAGES_DIR.exists()
    if dataset_exists:
        image_count = len(list(DATASET_IMAGES_DIR.glob("*.png")))
        print(f"✓ Датасет: {DATASET_IMAGES_DIR}")
        print(f"  Изображений: {image_count}")
    else:
        print(f"✗ Датасет не найден: {DATASET_IMAGES_DIR}")

    print()

    # Проверяем наличие изображений для обработки
    images_exist = IMAGES_DIR.exists()
    if images_exist:
        image_count = len(list(IMAGES_DIR.glob("*.png")))
        print(f"✓ Изображения для обработки: {IMAGES_DIR}")
        print(f"  Изображений: {image_count}")
    else:
        print(f"✗ Директория с изображениями не найдена: {IMAGES_DIR}")

    print()
    print("=" * 80)

    return {
        'model_exists': model_exists,
        'dataset_exists': dataset_exists,
        'images_exist': images_exist
    }


def print_config():
    """Выводит текущую конфигурацию."""
    config = get_config()

    print("\nТекущая конфигурация:")
    print("-" * 80)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()


def mode_train(args):
    """
    Режим обучения модели.

    Args:
        args: Аргументы командной строки
    """
    print("\nЗапуск обучения модели...")
    print()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        force_retrain=args.force
    )


def mode_detect(args):
    """
    Режим детектирования пластины.

    Args:
        args: Аргументы командной строки
    """
    print("\nЗапуск детектирования...")
    print()

    detect(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        debug=not args.no_debug
    )


def mode_calibrate(args):
    """
    Режим калибровки камеры.

    Выполняет полный pipeline:
    1. Детектирование квадратов на пластине
    2. Нумерация квадратов (черный круг = #1)
    3. Решение PnP задачи
    4. Оценка точности метода
    5. (опционально) Визуализация робота

    Args:
        args: Аргументы командной строки
    """
    from calibrate import calibrate

    print("\nЗапуск калибровки камеры...")
    print(f"Размер сетки: {args.grid_size}x{args.grid_size}")
    print()

    calibrate(
        input_path=args.input,
        detection_path=args.detection,
        output_path=args.output,
        grid_size=args.grid_size,
        debug=not args.no_debug
    )


def mode_robot(args):
    """
    Режим визуализации робота ABB IRB-1600.

    Args:
        args: Аргументы командной строки
    """
    from src.robot_kinematics import ABBIRB1600, RobotVisualizer

    print("\nВизуализация робота ABB IRB-1600-10/1.45")
    print("=" * 60)

    # Создаем робота
    robot = ABBIRB1600()
    visualizer = RobotVisualizer(robot)

    # Парсим углы сочленений
    if args.joints:
        joint_angles = np.array([float(x) for x in args.joints.split(',')])
        if len(joint_angles) != 6:
            print("Ошибка: нужно указать 6 углов сочленений")
            return
        # Преобразуем в радианы
        joint_angles = np.radians(joint_angles)
    else:
        # Позиция по умолчанию
        joint_angles = np.zeros(6)

    # Проверяем пределы углов
    valid, violations = robot.check_joint_limits(joint_angles)
    if not valid:
        print(f"Предупреждение: углы выходят за пределы для сочленений: {violations}")

    # Вычисляем прямую кинематику
    tcp_pose = robot.get_tcp_pose(joint_angles)

    print(f"\nУглы сочленений (deg):")
    for i, angle in enumerate(joint_angles):
        print(f"  J{i+1}: {np.degrees(angle):.2f}")

    print(f"\nПозиция TCP (mm):")
    print(f"  X: {tcp_pose['position']['x']:.2f}")
    print(f"  Y: {tcp_pose['position']['y']:.2f}")
    print(f"  Z: {tcp_pose['position']['z']:.2f}")

    print(f"\nОриентация TCP (deg):")
    print(f"  Roll:  {tcp_pose['euler_angles']['roll']:.2f}")
    print(f"  Pitch: {tcp_pose['euler_angles']['pitch']:.2f}")
    print(f"  Yaw:   {tcp_pose['euler_angles']['yaw']:.2f}")

    # Визуализация
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    img = visualizer.visualize(joint_angles, tcp_pose, "ABB IRB-1600-10/1.45")
    output_file = output_path / "robot_visualization.png"
    save_image(img, output_file)

    print(f"\nВизуализация сохранена: {output_file}")

    # Вычисляем Якобиан
    if args.jacobian:
        J = robot.jacobian(joint_angles)
        print("\nЯкобиан робота (6x6):")
        print(J)


def mode_info(args):
    """
    Режим вывода информации о системе.

    Args:
        args: Аргументы командной строки
    """
    status = check_system_status()

    if args.config:
        print_config()

    # Даем рекомендации
    print("\nРекомендации:")
    print("-" * 80)

    if not status['dataset_exists']:
        print("1. Подготовьте датасет:")
        print(f"   - Поместите изображения в: {DATASET_IMAGES_DIR}")
        print(f"   - Поместите маски в: {DATASET_IMAGES_DIR.parent / 'masks'}")

    if not status['model_exists']:
        print("2. Обучите модель:")
        print("   python main.py train")
        print("   или")
        print("   python train.py")

    if not status['images_exist']:
        print("3. Подготовьте изображения для обработки:")
        print(f"   - Поместите изображения в: {IMAGES_DIR}")

    if status['model_exists'] and status['images_exist']:
        print("Система готова к работе!")
        print("  Детектирование пластины: python main.py detect")
        print("  Калибровка камеры:       python main.py calibrate")
        print("  Визуализация робота:     python main.py robot")

    print()


def main():
    """Главная функция."""
    parser = argparse.ArgumentParser(
        description='Система детектирования и калибровки камеры по калибровочной пластине',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:

  # Вывести информацию о системе
  python main.py info

  # Обучить модель YOLO
  python main.py train --epochs 50

  # Детектировать пластину на изображениях
  python main.py detect

  # Калибровка камеры (детектирование квадратов + PnP)
  python main.py calibrate

  # Калибровка с указанием размера сетки
  python main.py calibrate --grid-size 6

  # Визуализация робота ABB IRB-1600
  python main.py robot

  # Визуализация робота с заданными углами сочленений
  python main.py robot --joints "30,45,0,-90,0,0"
        """
    )

    subparsers = parser.add_subparsers(dest='mode', help='Режим работы')

    # Режим info
    parser_info = subparsers.add_parser('info', help='Информация о системе')
    parser_info.add_argument(
        '--config',
        action='store_true',
        help='Показать конфигурацию'
    )

    # Режим train
    parser_train = subparsers.add_parser('train', help='Обучение модели YOLO')
    parser_train.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Количество эпох (default: 100)'
    )
    parser_train.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Размер батча (default: 8)'
    )
    parser_train.add_argument(
        '--image-size',
        type=int,
        default=640,
        help='Размер изображения (default: 640)'
    )
    parser_train.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Скорость обучения (default: 0.001)'
    )
    parser_train.add_argument(
        '--patience',
        type=int,
        default=20,
        help='Early stopping patience (default: 20)'
    )
    parser_train.add_argument(
        '--force',
        action='store_true',
        help='Переобучить, даже если модель существует'
    )

    # Режим detect
    parser_detect = subparsers.add_parser('detect', help='Детектирование пластины')
    parser_detect.add_argument(
        '--input',
        type=str,
        default=str(IMAGES_DIR),
        help=f'Путь к изображению/директории (default: {IMAGES_DIR})'
    )
    parser_detect.add_argument(
        '--output',
        type=str,
        default=str(OUTPUT_DIR),
        help=f'Путь для результатов (default: {OUTPUT_DIR})'
    )
    parser_detect.add_argument(
        '--model',
        type=str,
        default=None,
        help='Путь к модели (default: использовать обученную)'
    )
    parser_detect.add_argument(
        '--no-debug',
        action='store_true',
        help='Отключить отладочные изображения'
    )

    # Режим calibrate
    parser_calibrate = subparsers.add_parser('calibrate',
        help='Калибровка камеры (детектирование квадратов + PnP)')
    parser_calibrate.add_argument(
        '--input',
        type=str,
        default=str(IMAGES_DIR),
        help=f'Путь к изображениям (default: {IMAGES_DIR})'
    )
    parser_calibrate.add_argument(
        '--detection',
        type=str,
        default=str(OUTPUT_DIR),
        help=f'Путь к результатам детектирования (default: {OUTPUT_DIR})'
    )
    parser_calibrate.add_argument(
        '--output',
        type=str,
        default=str(OUTPUT_DIR / "calibration"),
        help='Путь для результатов калибровки'
    )
    parser_calibrate.add_argument(
        '--grid-size',
        type=int,
        default=6,
        help='Размер сетки квадратов NxN (default: 6)'
    )
    parser_calibrate.add_argument(
        '--no-debug',
        action='store_true',
        help='Отключить отладочные изображения'
    )

    # Режим robot
    parser_robot = subparsers.add_parser('robot',
        help='Визуализация робота ABB IRB-1600')
    parser_robot.add_argument(
        '--joints',
        type=str,
        default=None,
        help='Углы сочленений через запятую в градусах (пример: "30,45,0,-90,0,0")'
    )
    parser_robot.add_argument(
        '--output',
        type=str,
        default=str(OUTPUT_DIR / "robot"),
        help='Путь для сохранения визуализации'
    )
    parser_robot.add_argument(
        '--jacobian',
        action='store_true',
        help='Вывести матрицу Якобиана'
    )

    args = parser.parse_args()

    # Если режим не указан, показываем информацию
    if args.mode is None:
        check_system_status()
        print("\nИспользуйте --help для просмотра доступных команд")
        print("Пример: python main.py info")
        return

    # Выполняем соответствующий режим
    if args.mode == 'info':
        mode_info(args)
    elif args.mode == 'train':
        mode_train(args)
    elif args.mode == 'detect':
        mode_detect(args)
    elif args.mode == 'calibrate':
        mode_calibrate(args)
    elif args.mode == 'robot':
        mode_robot(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nПрограмма прервана пользователем")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nОшибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
