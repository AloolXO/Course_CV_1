"""
Скрипт для калибровки камеры с использованием детектированных квадратов.

Использует результаты детектирования пластины и выполняет:
1. Детектирование квадратов на пластине
2. Нумерацию квадратов (черный круг = 1)
3. Решение PnP задачи -> TCP Position и TCP Orientation
4. Сохранение калибровочных данных

ВАЖНО: PnP задача возвращает позицию и ориентацию камеры (TCP) относительно
калибровочной пластины. Если камера установлена на фланце робота, то
результат PnP - это позиция TCP робота в системе координат пластины.
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
import json
from tqdm import tqdm

from src.config import OUTPUT_DIR, IMAGES_DIR, DEBUG_DIR
from src.square_detector import SquareDetector
from src.utils import load_image, save_image, save_json, load_json


def extract_tcp_pose_from_pnp(pnp_solution: dict) -> dict:
    """
    Извлекает TCP Position и TCP Orientation из решения PnP.

    PnP задача определяет положение камеры относительно калибровочной пластины.
    Если камера закреплена на фланце робота (TCP), то:
    - tvec = TCP Position (позиция камеры/TCP в системе координат пластины)
    - rvec -> euler_angles = TCP Orientation (ориентация камеры/TCP)

    Args:
        pnp_solution: Результат solve_pnp()

    Returns:
        Словарь с TCP Position и TCP Orientation
    """
    if not pnp_solution or not pnp_solution.get('success'):
        return {
            'success': False,
            'message': 'PnP solution not available'
        }

    # Извлекаем tvec - это позиция камеры (TCP) в системе координат пластины
    tvec = np.array(pnp_solution['tvec'])

    # TCP Position в мм (пластина = начало координат)
    tcp_position = {
        'x_mm': float(tvec[0]),
        'y_mm': float(tvec[1]),
        'z_mm': float(tvec[2]),
        'distance_mm': float(np.linalg.norm(tvec))
    }

    # TCP Orientation из углов Эйлера
    euler = pnp_solution['euler_angles']
    tcp_orientation = {
        'roll_deg': float(euler['roll']),
        'pitch_deg': float(euler['pitch']),
        'yaw_deg': float(euler['yaw'])
    }

    # Матрица поворота для полноты
    rotation_matrix = np.array(pnp_solution['rotation_matrix'])

    return {
        'success': True,
        'tcp_position': tcp_position,
        'tcp_orientation': tcp_orientation,
        'rotation_matrix': rotation_matrix.tolist(),
        'rvec': pnp_solution['rvec'],
        'tvec': pnp_solution['tvec'],
        'coordinate_system': 'plate_origin_at_square_1',
        'description': 'TCP pose in calibration plate coordinate system'
    }


class CalibrationPipeline:
    """Pipeline для калибровки камеры на основе квадратов."""

    def __init__(self, grid_size: int = 6, debug_mode: bool = True):
        """
        Инициализация pipeline калибровки.

        Args:
            grid_size: Размер сетки квадратов (NxN)
            debug_mode: Режим отладки
        """
        self.grid_size = grid_size
        self.debug_mode = debug_mode
        self.detector = SquareDetector(grid_size=grid_size, debug_mode=debug_mode)

    def process_detection_result(self, image_path: Path,
                                 detection_json_path: Path) -> dict:
        """
        Обрабатывает результат детектирования для одного изображения.

        Args:
            image_path: Путь к изображению
            detection_json_path: Путь к JSON с результатами детектирования

        Returns:
            Словарь с результатами калибровки
        """
        debug_name = image_path.stem

        # Загружаем изображение
        image = load_image(image_path)
        h, w = image.shape[:2]

        result = {
            'image_name': image_path.name,
            'image_path': str(image_path),
            'image_size': {'width': w, 'height': h},
            'timestamp': datetime.now().isoformat(),
            'success': False,
            'message': '',
            'numbered_squares': None,
            'pnp_solution': None
        }

        try:
            # Загружаем результат детектирования
            if not detection_json_path.exists():
                result['message'] = f'Detection JSON not found: {detection_json_path}'
                return result

            detection_data = load_json(detection_json_path)

            if not detection_data.get('success', False):
                result['message'] = 'Plate detection was not successful'
                return result

            if detection_data.get('corners') is None:
                result['message'] = 'No plate corners found in detection data'
                return result

            # Извлекаем углы пластины
            plate_corners = np.array(detection_data['corners'])

            # Обрабатываем регион пластины
            calibration_result = self.detector.process_plate_region(
                image, plate_corners, debug_name
            )

            if calibration_result['success']:
                result['success'] = True
                result['message'] = calibration_result['message']
                result['numbered_squares'] = calibration_result['numbered_squares']
                result['pnp_solution'] = calibration_result['pnp_solution']
                result['num_squares'] = calibration_result['num_squares']

                # Извлекаем TCP pose из PnP решения
                tcp_pose = extract_tcp_pose_from_pnp(calibration_result['pnp_solution'])
                result['tcp_pose'] = tcp_pose
            else:
                result['message'] = calibration_result['message']

        except Exception as e:
            result['message'] = f'Error processing image: {str(e)}'
            print(f"Ошибка при обработке {image_path.name}: {e}")
            import traceback
            traceback.print_exc()

        return result

    def visualize_calibration(self, image_path: Path,
                             calibration_result: dict,
                             output_path: Path):
        """
        Визуализирует результаты калибровки.

        ВАЖНО: Визуализация показывает координаты внутри ROI пластины,
        а не в исходном изображении. Все детектирование происходит
        только в границах выровненной пластины.

        Args:
            image_path: Путь к исходному изображению
            calibration_result: Результаты калибровки
            output_path: Путь для сохранения визуализации
        """
        # Загружаем исходное изображение для визуализации контекста
        original_image = load_image(image_path)

        # Создаем визуализацию на ROI пластины
        if calibration_result['success'] and calibration_result['numbered_squares']:
            # Загружаем ROI пластины из debug
            debug_name = image_path.stem
            roi_path = DEBUG_DIR / f"{debug_name}_0_plate_roi.png"

            if roi_path.exists():
                plate_roi = load_image(roi_path)
            else:
                # Если ROI нет, используем исходное изображение
                plate_roi = original_image.copy()

            numbered_squares = calibration_result['numbered_squares']

            # Рисуем на ROI пластины
            for num, square_data in numbered_squares.items():
                vertices = np.array(square_data['vertices'])
                center = np.array(square_data['center']).astype(int)
                is_reference = square_data.get('is_reference', False)

                # Цвет для референсного квадрата (с черным кругом)
                color = (0, 0, 255) if is_reference else (0, 255, 0)

                # Рисуем квадрат
                cv2.polylines(plate_roi, [vertices.astype(np.int32)], True, color, 2)

                # Рисуем номер
                font_scale = 0.8 if is_reference else 0.6
                thickness = 2 if is_reference else 1
                cv2.putText(plate_roi, str(num), tuple(center),
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

            # Добавляем информацию о TCP pose (результат PnP)
            if calibration_result.get('tcp_pose') and calibration_result['tcp_pose'].get('success'):
                tcp = calibration_result['tcp_pose']
                pos = tcp['tcp_position']
                orient = tcp['tcp_orientation']
                pnp = calibration_result['pnp_solution']
                error = pnp['reprojection_error']

                info_text = [
                    f"=== TCP POSE (from PnP) ===",
                    f"Squares detected: {calibration_result['num_squares']}",
                    f"--- TCP Position (mm) ---",
                    f"  X: {pos['x_mm']:.2f}",
                    f"  Y: {pos['y_mm']:.2f}",
                    f"  Z: {pos['z_mm']:.2f}",
                    f"  Distance: {pos['distance_mm']:.2f}",
                    f"--- TCP Orientation (deg) ---",
                    f"  Roll:  {orient['roll_deg']:.2f}",
                    f"  Pitch: {orient['pitch_deg']:.2f}",
                    f"  Yaw:   {orient['yaw_deg']:.2f}",
                    f"--- Accuracy ---",
                    f"  Reproj Error: {error:.2f}px"
                ]

                y_offset = 25
                for i, text in enumerate(info_text):
                    cv2.putText(plate_roi, text, (10, y_offset + i * 22),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    color = (0, 200, 0) if "===" in text or "---" in text else (0, 255, 0)
                    cv2.putText(plate_roi, text, (10, y_offset + i * 22),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Сохраняем визуализацию ROI
            save_image(plate_roi, output_path)

        else:
            # При ошибке используем исходное изображение
            image = original_image.copy()
            cv2.putText(image, calibration_result['message'], (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            save_image(image, output_path)

    def process_directory(self, input_dir: Path,
                         detection_dir: Path,
                         output_dir: Path) -> dict:
        """
        Обрабатывает все изображения в директории.

        Args:
            input_dir: Директория с исходными изображениями
            detection_dir: Директория с результатами детектирования
            output_dir: Директория для сохранения калибровки

        Returns:
            Словарь со статистикой
        """
        # Находим все PNG изображения
        image_files = sorted(input_dir.glob("*.png"))

        if not image_files:
            print(f"Не найдено PNG изображений в {input_dir}")
            return {'total': 0, 'success': 0, 'failed': 0}

        print(f"\nНайдено {len(image_files)} изображений для калибровки")
        print("=" * 80)

        results_list = []
        stats = {'total': len(image_files), 'success': 0, 'failed': 0}

        # Обрабатываем каждое изображение
        for image_path in tqdm(image_files, desc="Калибровка изображений"):
            # Находим соответствующий JSON с детектированием
            detection_json_path = detection_dir / f"{image_path.stem}.json"

            # Выполняем калибровку
            result = self.process_detection_result(image_path, detection_json_path)
            results_list.append(result)

            # Обновляем статистику
            if result['success']:
                stats['success'] += 1
            else:
                stats['failed'] += 1

            # Визуализируем результат
            output_image_path = output_dir / f"{image_path.stem}_calibrated.png"
            self.visualize_calibration(image_path, result, output_image_path)

            # Сохраняем JSON для каждого изображения
            json_path = output_dir / f"{image_path.stem}_calibration.json"
            save_json(result, json_path, indent=2)

        # Сохраняем общий отчет
        summary = {
            'statistics': stats,
            'processing_date': datetime.now().isoformat(),
            'grid_size': self.grid_size,
            'results': results_list
        }

        summary_path = output_dir / "calibration_summary.json"
        save_json(summary, summary_path, indent=2)

        # Сохраняем сводку всех успешных калибровок
        successful_calibrations = [r for r in results_list if r['success']]
        if successful_calibrations:
            # Извлекаем ключевые данные для робота
            robot_calibration_data = {
                'calibration_date': datetime.now().isoformat(),
                'num_images': len(successful_calibrations),
                'calibrations': []
            }

            for calib in successful_calibrations:
                if calib.get('tcp_pose') and calib['tcp_pose'].get('success'):
                    tcp = calib['tcp_pose']
                    pnp = calib['pnp_solution']

                    robot_calibration_data['calibrations'].append({
                        'image_name': calib['image_name'],
                        'num_squares': calib['num_squares'],
                        # TCP Position и Orientation - главный результат
                        'tcp_position': tcp['tcp_position'],
                        'tcp_orientation': tcp['tcp_orientation'],
                        # Дополнительные данные
                        'rotation_vector': pnp['rvec'],
                        'translation_vector': pnp['tvec'],
                        'rotation_matrix': tcp['rotation_matrix'],
                        'reprojection_error': pnp['reprojection_error'],
                        'camera_matrix': pnp['camera_matrix'],
                        'coordinate_system': tcp['coordinate_system']
                    })

            robot_data_path = output_dir / "robot_calibration_data.json"
            save_json(robot_calibration_data, robot_data_path, indent=2)

            print("\n" + "=" * 80)
            print("КАЛИБРОВКА ЗАВЕРШЕНА")
            print("=" * 80)
            print(f"Всего изображений: {stats['total']}")
            print(f"Успешно откалиброваны: {stats['success']}")
            print(f"Не удалось откалибровать: {stats['failed']}")
            print(f"Результаты сохранены в: {output_dir}")
            print(f"Общий отчет: {summary_path}")
            print(f"Данные для робота: {robot_data_path}")

            if self.debug_mode:
                print(f"Отладочные изображения: {DEBUG_DIR}")

        return stats


def calibrate(input_path: str,
             detection_path: str,
             output_path: str,
             grid_size: int = 6,
             debug: bool = True):
    """
    Выполняет калибровку камеры на основе детектированных пластин.

    Args:
        input_path: Путь к изображению или директории с изображениями
        detection_path: Путь к результатам детектирования
        output_path: Путь для сохранения результатов калибровки
        grid_size: Размер сетки квадратов (NxN)
        debug: Режим отладки
    """
    input_path = Path(input_path)
    detection_path = Path(detection_path)
    output_path = Path(output_path)

    # Создаем pipeline
    pipeline = CalibrationPipeline(grid_size=grid_size, debug_mode=debug)

    # Создаем выходную директорию
    output_path.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        # Обрабатываем одно изображение
        print(f"Калибровка изображения: {input_path}")

        detection_json = detection_path / f"{input_path.stem}.json"
        result = pipeline.process_detection_result(input_path, detection_json)

        # Визуализируем
        output_image_path = output_path / f"{input_path.stem}_calibrated.png"
        pipeline.visualize_calibration(input_path, result, output_image_path)

        # Сохраняем JSON
        json_path = output_path / f"{input_path.stem}_calibration.json"
        save_json(result, json_path, indent=2)

        print(f"\nРезультат: {result['message']}")
        if result['success']:
            print(f"Количество квадратов: {result['num_squares']}")
            if result.get('tcp_pose') and result['tcp_pose'].get('success'):
                tcp = result['tcp_pose']
                pos = tcp['tcp_position']
                orient = tcp['tcp_orientation']
                pnp = result['pnp_solution']

                print(f"\n=== TCP POSE (результат PnP) ===")
                print(f"TCP Position (в системе координат пластины):")
                print(f"  X: {pos['x_mm']:.2f} мм")
                print(f"  Y: {pos['y_mm']:.2f} мм")
                print(f"  Z: {pos['z_mm']:.2f} мм")
                print(f"  Расстояние: {pos['distance_mm']:.2f} мм")
                print(f"\nTCP Orientation:")
                print(f"  Roll:  {orient['roll_deg']:.2f}°")
                print(f"  Pitch: {orient['pitch_deg']:.2f}°")
                print(f"  Yaw:   {orient['yaw_deg']:.2f}°")
                print(f"\nТочность:")
                print(f"  Ошибка репроекции: {pnp['reprojection_error']:.2f} пикселей")

    elif input_path.is_dir():
        # Обрабатываем директорию
        pipeline.process_directory(input_path, detection_path, output_path)

    else:
        print(f"Ошибка: {input_path} не существует")


def main():
    """Главная функция скрипта калибровки."""
    parser = argparse.ArgumentParser(
        description='Калибровка камеры на основе детектированных квадратов'
    )

    parser.add_argument(
        '--input',
        type=str,
        default=str(IMAGES_DIR),
        help=f'Путь к изображению или директории (default: {IMAGES_DIR})'
    )

    parser.add_argument(
        '--detection',
        type=str,
        default=str(OUTPUT_DIR),
        help=f'Путь к результатам детектирования (default: {OUTPUT_DIR})'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=str(OUTPUT_DIR / "calibration"),
        help='Путь для сохранения результатов калибровки'
    )

    parser.add_argument(
        '--grid-size',
        type=int,
        default=6,
        help='Размер сетки квадратов NxN (default: 6)'
    )

    parser.add_argument(
        '--no-debug',
        action='store_true',
        help='Отключить сохранение отладочных изображений'
    )

    args = parser.parse_args()

    calibrate(
        input_path=args.input,
        detection_path=args.detection,
        output_path=args.output,
        grid_size=args.grid_size,
        debug=not args.no_debug
    )


if __name__ == '__main__':
    main()
