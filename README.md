# Система детектирования и калибровки камеры по калибровочной пластине

Продвинутая модульная система для автоматического детектирования калибровочной пластины, детектирования квадратов, решения PnP задачи и визуализации робота ABB IRB-1600.

---

## Содержание

1. [Возможности](#возможности)
2. [Структура проекта](#структура-проекта)
3. [Установка](#установка)
4. [Быстрый старт](#быстрый-старт)
5. [Режимы работы](#режимы-работы)
6. [Алгоритм калибровки](#алгоритм-калибровки)
7. [Модули системы](#модули-системы)
8. [Математическое обоснование](#математическое-обоснование)
9. [Результаты](#результаты)

---

## Возможности

- **Детектирование пластины**: YOLOv8 + Traditional CV для точной локализации
- **Детектирование квадратов**: Hough Transform + RANSAC фильтрация
- **Нумерация квадратов**: Автоматическое определение квадрата с черным кругом (#1)
- **PnP решение**: Определение положения и ориентации камеры относительно пластины
- **Оценка точности**: Ошибка репроекции, RMSE, неопределенность позиции
- **Визуализация робота**: Кинематическая модель ABB IRB-1600-10/1.45 с отображением TCP

---

## Структура проекта

```
Course_CV_2/
├── main.py                 # Главный скрипт (точка входа)
├── train.py                # Обучение модели YOLO
├── detect.py               # Детектирование пластины
├── calibrate.py            # Калибровка камеры
├── test_square_detection.py # Тестирование детектирования квадратов
├── README.md               # Документация
│
├── src/                    # Модули системы
│   ├── config.py           # Конфигурация и параметры
│   ├── model.py            # Обертка над YOLOv8
│   ├── preprocessing.py    # Предобработка изображений
│   ├── postprocessing.py   # Постобработка (уточнение углов)
│   ├── square_detector.py  # Детектирование квадратов и PnP
│   ├── pnp_solver.py       # Точное решение PnP задачи
│   ├── robot_kinematics.py # Кинематика робота ABB IRB-1600
│   ├── data_loader.py      # Загрузка и аугментация данных
│   └── utils.py            # Вспомогательные функции
│
├── images/                 # Изображения для обработки
├── dataset/                # Обучающий датасет
│   ├── images/             # Изображения
│   └── masks/              # Маски
├── output/                 # Результаты
│   ├── calibration/        # Результаты калибровки
│   └── robot/              # Визуализация робота
├── debug/                  # Отладочные изображения
└── models/                 # Обученные модели
```

---

## Установка

### Требования

- Python 3.8+
- CUDA (опционально, для GPU ускорения)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

Основные зависимости:
- `ultralytics` (YOLOv8)
- `opencv-python`
- `numpy`
- `scikit-learn`
- `albumentations`
- `tqdm`

---

## Быстрый старт

### 1. Проверка системы

```bash
python main.py info
```

### 2. Обучение модели (если нужно)

```bash
python main.py train --epochs 100
```

### 3. Детектирование пластины

```bash
python main.py detect --input images/
```

### 4. Калибровка камеры

```bash
python main.py calibrate --grid-size 6
```

### 5. Визуализация робота

```bash
python main.py robot --joints "30,45,0,-90,0,0"
```

---

## Режимы работы

### `info` - Информация о системе

```bash
python main.py info [--config]
```

Выводит статус системы: наличие модели, датасета, изображений.

### `train` - Обучение модели

```bash
python main.py train [OPTIONS]

Options:
  --epochs INT        Количество эпох (default: 100)
  --batch-size INT    Размер батча (default: 8)
  --image-size INT    Размер изображения (default: 640)
  --learning-rate FLOAT  Скорость обучения (default: 0.001)
  --patience INT      Early stopping patience (default: 20)
  --force             Переобучить модель
```

### `detect` - Детектирование пластины

```bash
python main.py detect [OPTIONS]

Options:
  --input PATH        Путь к изображениям (default: images/)
  --output PATH       Путь для результатов (default: output/)
  --model PATH        Путь к модели
  --no-debug          Отключить отладочные изображения
```

Результат: JSON с координатами углов пластины + визуализация.

### `calibrate` - Калибровка камеры

```bash
python main.py calibrate [OPTIONS]

Options:
  --input PATH        Путь к изображениям (default: images/)
  --detection PATH    Путь к результатам детектирования (default: output/)
  --output PATH       Путь для результатов калибровки
  --grid-size INT     Размер сетки NxN (default: 6)
  --no-debug          Отключить отладочные изображения
```

Результат:
- `*_calibration.json` - результаты для каждого изображения
- `robot_calibration_data.json` - данные для робота
- `calibration_summary.json` - общая статистика
- Визуализация с нумерованными квадратами

### `robot` - Визуализация робота

```bash
python main.py robot [OPTIONS]

Options:
  --joints STR        Углы сочленений через запятую (градусы)
                      Пример: "30,45,0,-90,0,0"
  --output PATH       Путь для визуализации
  --jacobian          Вывести матрицу Якобиана
```

Результат: Изображение робота с TCP и системами координат.

---

## Алгоритм калибровки

### Pipeline обработки

```
Изображение
    ↓
[1] Детектирование пластины (YOLO)
    ↓
[2] Извлечение ROI с выравниванием перспективы
    ↓
[3] Скользящее окно (фильтрация)
    ↓
[4] Детектирование линий (cv::HoughLinesP)
    ↓
[5] Классификация линий (горизонтальные/вертикальные)
    ↓
[6] Группировка линий в сетку
    ↓
[7] Формирование квадратов из пересечений
    ↓
[8] Фильтрация по размеру (отсев маленьких)
    ↓
[9] Детекция черного круга (квадрат #1)
    ↓
[10] Нумерация квадратов (слева направо, сверху вниз)
    ↓
[11] Решение PnP задачи (RANSAC + LM уточнение)
    ↓
[12] Оценка точности (репроекция, RMSE)
    ↓
Результат калибровки
```

### Нумерация квадратов

1. **Квадрат #1** - всегда квадрат с черным кругом внутри
2. **Остальные квадраты** - нумеруются слева направо, сверху вниз
3. Детекция черного круга использует:
   - Среднюю яркость центральной области
   - Контраст между центром и краями
   - Hough Circle Transform

---

## Модули системы

### `square_detector.py`

Основной модуль детектирования квадратов:

```python
from src.square_detector import SquareDetector

detector = SquareDetector(grid_size=6, debug_mode=True)
result = detector.process_plate_region(image, plate_corners, debug_name="test")

# result содержит:
# - numbered_squares: {1: {vertices, center, is_reference}, 2: {...}, ...}
# - pnp_solution: {rvec, tvec, euler_angles, reprojection_error, ...}
# - pipeline_states: состояния после каждого шага
```

### `pnp_solver.py`

Точное решение PnP задачи:

```python
from src.pnp_solver import PnPSolver

solver = PnPSolver(camera_matrix, dist_coeffs)
result = solver.solve(object_points, image_points, use_ransac=True)
metrics = solver.evaluate_accuracy(object_points, image_points, result)
```

### `robot_kinematics.py`

Кинематика робота ABB IRB-1600:

```python
from src.robot_kinematics import ABBIRB1600, RobotVisualizer

robot = ABBIRB1600()
visualizer = RobotVisualizer(robot)

# Прямая кинематика
joint_angles = np.radians([30, 45, 0, -90, 0, 0])
tcp_pose = robot.get_tcp_pose(joint_angles)

# Визуализация
img = visualizer.visualize(joint_angles, tcp_pose)
```

---

## Математическое обоснование

### 1. Преобразование Хафа для линий

```
ρ = x·cos(θ) + y·sin(θ)
```

### 2. Пересечение двух линий

```
t = ((x1-x3)(y3-y4) - (y1-y3)(x3-x4)) / ((x1-x2)(y3-y4) - (y1-y2)(x3-x4))
x = x1 + t(x2-x1)
y = y1 + t(y2-y1)
```

### 3. PnP задача

```
s·[u, v, 1]ᵀ = K·[R|t]·[X, Y, Z, 1]ᵀ
```

Где:
- `K` - матрица камеры (intrinsic)
- `R` - матрица поворота 3x3
- `t` - вектор смещения 3x1

### 4. Ошибка репроекции

```
E = (1/N) · Σ ||pᵢ - π(K, R, t, Pᵢ)||
```

### 5. DH параметры робота ABB IRB-1600

| Joint | a (mm) | α (rad) | d (mm) | θ offset |
|-------|--------|---------|--------|----------|
| 1     | 150    | -π/2    | 486.5  | 0        |
| 2     | 700    | 0       | 0      | -π/2     |
| 3     | 0      | -π/2    | 0      | 0        |
| 4     | 0      | π/2     | 600    | 0        |
| 5     | 0      | -π/2    | 0      | 0        |
| 6     | 0      | 0       | 65     | 0        |

---

## Результаты

### TCP Position и TCP Orientation

**Главный результат калибровки** - позиция и ориентация TCP (Tool Center Point) камеры
относительно калибровочной пластины:

- **TCP Position (X, Y, Z)** - координаты камеры в системе координат пластины (мм)
- **TCP Orientation (Roll, Pitch, Yaw)** - ориентация камеры в градусах

Если камера закреплена на фланце робота, эти данные можно использовать для:
- Определения положения робота относительно рабочей зоны
- Калибровки Hand-Eye системы
- Точного позиционирования инструмента

### Выходные файлы калибровки

1. **`*_calibration.json`** - результат для каждого изображения:
   ```json
   {
     "success": true,
     "num_squares": 36,
     "tcp_pose": {
       "success": true,
       "tcp_position": {
         "x_mm": 12.34,
         "y_mm": -5.67,
         "z_mm": 450.00,
         "distance_mm": 450.21
       },
       "tcp_orientation": {
         "roll_deg": 2.5,
         "pitch_deg": -1.2,
         "yaw_deg": 0.8
       },
       "coordinate_system": "plate_origin_at_square_1"
     },
     "numbered_squares": {
       "1": {"vertices": [...], "center": [...], "is_reference": true},
       "2": {"vertices": [...], "center": [...], "is_reference": false}
     },
     "pnp_solution": {
       "rvec": [...],
       "tvec": [...],
       "reprojection_error": 1.23
     }
   }
   ```

2. **`robot_calibration_data.json`** - сводные данные для робота:
   ```json
   {
     "calibration_date": "2025-12-25T12:00:00",
     "num_images": 5,
     "calibrations": [
       {
         "image_name": "image1.png",
         "tcp_position": {"x_mm": ..., "y_mm": ..., "z_mm": ...},
         "tcp_orientation": {"roll_deg": ..., "pitch_deg": ..., "yaw_deg": ...},
         "reprojection_error": 1.5
       }
     ]
   }
   ```

3. **Отладочные изображения** (в `debug/`):
   - `*_0_plate_roi.png` - извлеченный ROI
   - `*_2_edges.png` - края Canny
   - `*_3_detected_lines.png` - найденные линии
   - `*_4_squares_from_lines.png` - сформированные квадраты
   - `*_4a_grouped_lines.png` - сгруппированные линии сетки
   - `*_5_black_circle.png` - детектированный черный круг
   - `*_6_numbered_squares.png` - нумерованные квадраты

### Метрики точности

- **Ошибка репроекции**: < 3 пикселя (типично)
- **RMSE**: < 2 пикселя
- **Неопределенность позиции**: ~1 мм на 1 м расстояния

---

## Примеры использования

### Полный pipeline

```bash
# 1. Детектирование пластины
python main.py detect --input images/

# 2. Калибровка камеры
python main.py calibrate --grid-size 6

# 3. Визуализация робота
python main.py robot --joints "0,0,0,0,0,0"
```

### Использование в коде

```python
from calibrate import CalibrationPipeline, extract_tcp_pose_from_pnp
from src.utils import load_json
from pathlib import Path

# Создаём pipeline калибровки
pipeline = CalibrationPipeline(grid_size=6)

# Обрабатываем изображение
result = pipeline.process_detection_result(
    Path("images/test.png"),
    Path("output/test.json")
)

if result['success']:
    print(f"Найдено квадратов: {result['num_squares']}")

    # TCP Position и Orientation - главный результат
    tcp = result['tcp_pose']
    pos = tcp['tcp_position']
    orient = tcp['tcp_orientation']

    print(f"\nTCP Position:")
    print(f"  X: {pos['x_mm']:.2f} mm")
    print(f"  Y: {pos['y_mm']:.2f} mm")
    print(f"  Z: {pos['z_mm']:.2f} mm")

    print(f"\nTCP Orientation:")
    print(f"  Roll:  {orient['roll_deg']:.2f} deg")
    print(f"  Pitch: {orient['pitch_deg']:.2f} deg")
    print(f"  Yaw:   {orient['yaw_deg']:.2f} deg")

    print(f"\nОшибка репроекции: {result['pnp_solution']['reprojection_error']:.2f} px")
```

---

## Авторы

Курсовая работа, 2 курс, 3 семестр

**Версия**: 1.0.0

**Дата**: 2025-12-25
