"""
Модуль кинематики робота ABB IRB-1600-10/1.45

Робот ABB IRB-1600:
- Грузоподъемность: 10 кг
- Досягаемость: 1.45 м
- 6 степеней свободы (6 DOF)

DH параметры (Denavit-Hartenberg):
Формула преобразования:
T_i = Rot_z(θ_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(α_i)

Где:
- θ_i: угол поворота вокруг оси Z (переменный для вращательных сочленений)
- d_i: смещение вдоль оси Z
- a_i: смещение вдоль оси X
- α_i: угол поворота вокруг оси X
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import json
from pathlib import Path
from dataclasses import dataclass, asdict
import cv2


@dataclass
class DHParameters:
    """DH параметры для одного сочленения."""
    theta: float  # угол поворота вокруг Z (рад)
    d: float      # смещение вдоль Z (мм)
    a: float      # смещение вдоль X (мм)
    alpha: float  # угол поворота вокруг X (рад)


@dataclass
class JointLimits:
    """Пределы углов сочленений."""
    min_angle: float  # минимальный угол (рад)
    max_angle: float  # максимальный угол (рад)


class ABBIRB1600:
    """
    Кинематическая модель робота ABB IRB-1600-10/1.45.

    Система координат:
    - База робота: начало координат
    - X: вперед
    - Y: влево
    - Z: вверх

    DH параметры для IRB-1600-10/1.45:
    | Joint | a (mm) | α (rad) | d (mm) | θ offset |
    |-------|--------|---------|--------|----------|
    | 1     | 150    | -π/2    | 486.5  | 0        |
    | 2     | 700    | 0       | 0      | -π/2     |
    | 3     | 0      | -π/2    | 0      | 0        |
    | 4     | 0      | π/2     | 600    | 0        |
    | 5     | 0      | -π/2    | 0      | 0        |
    | 6     | 0      | 0       | 65     | 0        |
    """

    def __init__(self):
        """Инициализация параметров робота."""
        # DH параметры для ABB IRB-1600-10/1.45 (в мм и рад)
        self.dh_params = [
            DHParameters(theta=0, d=486.5, a=150, alpha=-np.pi/2),
            DHParameters(theta=-np.pi/2, d=0, a=700, alpha=0),
            DHParameters(theta=0, d=0, a=0, alpha=-np.pi/2),
            DHParameters(theta=0, d=600, a=0, alpha=np.pi/2),
            DHParameters(theta=0, d=0, a=0, alpha=-np.pi/2),
            DHParameters(theta=0, d=65, a=0, alpha=0),
        ]

        # Пределы углов сочленений (в радианах)
        self.joint_limits = [
            JointLimits(min_angle=np.radians(-180), max_angle=np.radians(180)),
            JointLimits(min_angle=np.radians(-90), max_angle=np.radians(110)),
            JointLimits(min_angle=np.radians(-230), max_angle=np.radians(50)),
            JointLimits(min_angle=np.radians(-200), max_angle=np.radians(200)),
            JointLimits(min_angle=np.radians(-115), max_angle=np.radians(115)),
            JointLimits(min_angle=np.radians(-400), max_angle=np.radians(400)),
        ]

        # Количество сочленений
        self.num_joints = 6

        # Текущие углы сочленений
        self.joint_angles = np.zeros(6)

    def dh_matrix(self, theta: float, d: float, a: float, alpha: float) -> np.ndarray:
        """
        Вычисляет матрицу преобразования по DH параметрам.

        Формула:
        T = Rot_z(θ) * Trans_z(d) * Trans_x(a) * Rot_x(α)

        T = | cos(θ)  -sin(θ)*cos(α)   sin(θ)*sin(α)  a*cos(θ) |
            | sin(θ)   cos(θ)*cos(α)  -cos(θ)*sin(α)  a*sin(θ) |
            | 0        sin(α)          cos(α)         d        |
            | 0        0               0              1        |

        Args:
            theta: угол поворота вокруг Z
            d: смещение вдоль Z
            a: смещение вдоль X
            alpha: угол поворота вокруг X

        Returns:
            Матрица преобразования 4x4
        """
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)

        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0,   sa,       ca,      d],
            [0,   0,        0,       1]
        ])

    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Прямая кинематика: вычисляет положение и ориентацию TCP.

        Args:
            joint_angles: углы сочленений (6,) в радианах

        Returns:
            Матрица преобразования 4x4 (положение и ориентация TCP)
        """
        T = np.eye(4)

        for i, (dh, angle) in enumerate(zip(self.dh_params, joint_angles)):
            # Добавляем угол сочленения к theta параметру
            theta = dh.theta + angle
            Ti = self.dh_matrix(theta, dh.d, dh.a, dh.alpha)
            T = T @ Ti

        self.joint_angles = joint_angles.copy()
        return T

    def get_joint_positions(self, joint_angles: np.ndarray) -> List[np.ndarray]:
        """
        Вычисляет положения всех сочленений для визуализации.

        Args:
            joint_angles: углы сочленений (6,) в радианах

        Returns:
            Список позиций сочленений [(x, y, z), ...]
        """
        positions = [np.array([0, 0, 0])]  # База
        T = np.eye(4)

        for i, (dh, angle) in enumerate(zip(self.dh_params, joint_angles)):
            theta = dh.theta + angle
            Ti = self.dh_matrix(theta, dh.d, dh.a, dh.alpha)
            T = T @ Ti
            positions.append(T[:3, 3].copy())

        return positions

    def get_tcp_pose(self, joint_angles: np.ndarray) -> Dict:
        """
        Получает позу TCP (Tool Center Point).

        Args:
            joint_angles: углы сочленений (6,) в радианах

        Returns:
            Словарь с позицией и ориентацией
        """
        T = self.forward_kinematics(joint_angles)

        # Извлекаем позицию
        position = T[:3, 3]

        # Извлекаем матрицу поворота
        R = T[:3, :3]

        # Вычисляем углы Эйлера (ZYX convention - yaw, pitch, roll)
        euler = self.rotation_matrix_to_euler(R)

        # Вычисляем кватернион
        quaternion = self.rotation_matrix_to_quaternion(R)

        return {
            'position': {
                'x': float(position[0]),
                'y': float(position[1]),
                'z': float(position[2])
            },
            'euler_angles': {
                'roll': float(np.degrees(euler[0])),
                'pitch': float(np.degrees(euler[1])),
                'yaw': float(np.degrees(euler[2]))
            },
            'quaternion': {
                'w': float(quaternion[0]),
                'x': float(quaternion[1]),
                'y': float(quaternion[2]),
                'z': float(quaternion[3])
            },
            'rotation_matrix': R.tolist(),
            'transform_matrix': T.tolist()
        }

    def rotation_matrix_to_euler(self, R: np.ndarray) -> np.ndarray:
        """
        Преобразует матрицу поворота в углы Эйлера (ZYX).

        Формулы:
        roll  = atan2(R[2,1], R[2,2])
        pitch = atan2(-R[2,0], sqrt(R[2,1]² + R[2,2]²))
        yaw   = atan2(R[1,0], R[0,0])

        Args:
            R: матрица поворота 3x3

        Returns:
            Углы Эйлера [roll, pitch, yaw] в радианах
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

    def rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """
        Преобразует матрицу поворота в кватернион.

        Формула:
        w = 0.5 * sqrt(1 + R[0,0] + R[1,1] + R[2,2])
        x = (R[2,1] - R[1,2]) / (4*w)
        y = (R[0,2] - R[2,0]) / (4*w)
        z = (R[1,0] - R[0,1]) / (4*w)

        Args:
            R: матрица поворота 3x3

        Returns:
            Кватернион [w, x, y, z]
        """
        trace = R[0, 0] + R[1, 1] + R[2, 2]

        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

        return np.array([w, x, y, z])

    def jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Вычисляет Якобиан робота.

        Якобиан связывает скорости в пространстве сочленений со скоростями
        в декартовом пространстве:

        v = J * q_dot

        где v = [vx, vy, vz, ωx, ωy, ωz]ᵀ - линейная и угловая скорости TCP
            q_dot - скорости сочленений

        Args:
            joint_angles: углы сочленений (6,)

        Returns:
            Якобиан 6x6
        """
        J = np.zeros((6, 6))

        # Вычисляем положения и ориентации всех сочленений
        T = np.eye(4)
        transforms = [T.copy()]

        for i, (dh, angle) in enumerate(zip(self.dh_params, joint_angles)):
            theta = dh.theta + angle
            Ti = self.dh_matrix(theta, dh.d, dh.a, dh.alpha)
            T = T @ Ti
            transforms.append(T.copy())

        # Позиция TCP
        p_tcp = T[:3, 3]

        # Вычисляем столбцы Якобиана
        for i in range(6):
            # Ось вращения i-го сочленения (ось Z в системе координат сочленения)
            z_i = transforms[i][:3, 2]

            # Позиция i-го сочленения
            p_i = transforms[i][:3, 3]

            # Линейная скорость: z_i × (p_tcp - p_i)
            J[:3, i] = np.cross(z_i, p_tcp - p_i)

            # Угловая скорость: z_i
            J[3:, i] = z_i

        return J

    def check_joint_limits(self, joint_angles: np.ndarray) -> Tuple[bool, List[int]]:
        """
        Проверяет, находятся ли углы в допустимых пределах.

        Args:
            joint_angles: углы сочленений (6,)

        Returns:
            (все_в_пределах, список_нарушений)
        """
        violations = []

        for i, (angle, limits) in enumerate(zip(joint_angles, self.joint_limits)):
            if angle < limits.min_angle or angle > limits.max_angle:
                violations.append(i)

        return len(violations) == 0, violations


class RobotVisualizer:
    """Класс для визуализации робота ABB IRB-1600."""

    def __init__(self, robot: ABBIRB1600):
        """
        Инициализация визуализатора.

        Args:
            robot: экземпляр робота ABBIRB1600
        """
        self.robot = robot

        # Параметры визуализации
        self.img_size = (800, 800)
        self.scale = 0.3  # пикселей на мм
        self.origin = np.array([400, 700])  # центр изображения

        # Цвета для сочленений
        self.joint_colors = [
            (255, 0, 0),    # J1 - синий
            (0, 255, 0),    # J2 - зеленый
            (0, 0, 255),    # J3 - красный
            (255, 255, 0),  # J4 - голубой
            (255, 0, 255),  # J5 - пурпурный
            (0, 255, 255),  # J6 - желтый
        ]

    def project_3d_to_2d(self, point_3d: np.ndarray, view: str = 'side') -> np.ndarray:
        """
        Проецирует 3D точку на 2D плоскость.

        Args:
            point_3d: точка в 3D [x, y, z]
            view: 'side' (XZ), 'top' (XY), 'front' (YZ)

        Returns:
            Точка в 2D [u, v]
        """
        if view == 'side':  # Вид сбоку (X-Z)
            u = self.origin[0] + point_3d[0] * self.scale
            v = self.origin[1] - point_3d[2] * self.scale
        elif view == 'top':  # Вид сверху (X-Y)
            u = self.origin[0] + point_3d[0] * self.scale
            v = self.origin[1] - point_3d[1] * self.scale
        else:  # Вид спереди (Y-Z)
            u = self.origin[0] + point_3d[1] * self.scale
            v = self.origin[1] - point_3d[2] * self.scale

        return np.array([int(u), int(v)])

    def draw_coordinate_frame(self, img: np.ndarray, T: np.ndarray,
                             origin_2d: np.ndarray, scale: float = 50) -> np.ndarray:
        """
        Рисует систему координат.

        Args:
            img: изображение
            T: матрица преобразования 4x4
            origin_2d: начало координат в 2D
            scale: масштаб осей

        Returns:
            Изображение с нарисованной СК
        """
        # Оси в локальной СК
        axes = np.array([
            [scale, 0, 0],  # X - красный
            [0, scale, 0],  # Y - зеленый
            [0, 0, scale],  # Z - синий
        ])

        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
        labels = ['X', 'Y', 'Z']

        R = T[:3, :3]

        for axis, color, label in zip(axes, colors, labels):
            # Преобразуем ось в мировую СК
            axis_world = R @ axis

            # Проецируем на 2D (используем XZ проекцию)
            end_2d = origin_2d + np.array([axis_world[0], -axis_world[2]]) * self.scale
            end_2d = end_2d.astype(int)

            cv2.arrowedLine(img, tuple(origin_2d), tuple(end_2d), color, 2, tipLength=0.3)
            cv2.putText(img, label, tuple(end_2d + [5, 5]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return img

    def visualize(self, joint_angles: np.ndarray,
                  tcp_pose: Optional[Dict] = None,
                  title: str = "ABB IRB-1600") -> np.ndarray:
        """
        Создает визуализацию робота.

        Args:
            joint_angles: углы сочленений (6,)
            tcp_pose: поза TCP (опционально)
            title: заголовок

        Returns:
            Изображение с визуализацией
        """
        # Создаем изображение
        img = np.ones((self.img_size[1], self.img_size[0], 3), dtype=np.uint8) * 255

        # Рисуем сетку
        for i in range(0, self.img_size[0], 50):
            cv2.line(img, (i, 0), (i, self.img_size[1]), (230, 230, 230), 1)
        for j in range(0, self.img_size[1], 50):
            cv2.line(img, (0, j), (self.img_size[0], j), (230, 230, 230), 1)

        # Получаем положения сочленений
        positions = self.robot.get_joint_positions(joint_angles)

        # Рисуем звенья робота
        for i in range(len(positions) - 1):
            p1_2d = self.project_3d_to_2d(positions[i])
            p2_2d = self.project_3d_to_2d(positions[i + 1])

            # Рисуем звено
            cv2.line(img, tuple(p1_2d), tuple(p2_2d), (100, 100, 100), 4)

        # Рисуем сочленения
        for i, pos in enumerate(positions):
            p_2d = self.project_3d_to_2d(pos)
            color = self.joint_colors[min(i, len(self.joint_colors) - 1)]
            cv2.circle(img, tuple(p_2d), 8, color, -1)
            cv2.circle(img, tuple(p_2d), 8, (0, 0, 0), 2)

            # Подпись сочленения
            if i < 6:
                cv2.putText(img, f"J{i+1}", tuple(p_2d + [-15, -15]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        # Рисуем систему координат TCP
        T = self.robot.forward_kinematics(joint_angles)
        tcp_2d = self.project_3d_to_2d(T[:3, 3])
        img = self.draw_coordinate_frame(img, T, tcp_2d, scale=30)

        # Рисуем базовую СК
        base_2d = self.project_3d_to_2d(np.array([0, 0, 0]))
        img = self.draw_coordinate_frame(img, np.eye(4), base_2d, scale=40)
        cv2.putText(img, "BASE", tuple(base_2d + [10, 20]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Рисуем информацию
        cv2.putText(img, title, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        # Углы сочленений
        y_offset = 60
        for i, angle in enumerate(joint_angles):
            text = f"J{i+1}: {np.degrees(angle):.1f} deg"
            cv2.putText(img, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.joint_colors[i], 1)

        # Позиция TCP
        if tcp_pose:
            pos = tcp_pose['position']
            euler = tcp_pose['euler_angles']

            y_offset = 220
            cv2.putText(img, "TCP Position (mm):", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(img, f"  X: {pos['x']:.1f}", (10, y_offset + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(img, f"  Y: {pos['y']:.1f}", (10, y_offset + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(img, f"  Z: {pos['z']:.1f}", (10, y_offset + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            cv2.putText(img, "TCP Orientation (deg):", (10, y_offset + 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(img, f"  Roll: {euler['roll']:.1f}", (10, y_offset + 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(img, f"  Pitch: {euler['pitch']:.1f}", (10, y_offset + 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(img, f"  Yaw: {euler['yaw']:.1f}", (10, y_offset + 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Легенда
        cv2.putText(img, "View: Side (X-Z)", (self.img_size[0] - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return img

    def save_visualization(self, joint_angles: np.ndarray,
                          output_path: Path,
                          tcp_pose: Optional[Dict] = None,
                          title: str = "ABB IRB-1600") -> None:
        """
        Сохраняет визуализацию в файл.

        Args:
            joint_angles: углы сочленений
            output_path: путь для сохранения
            tcp_pose: поза TCP
            title: заголовок
        """
        img = self.visualize(joint_angles, tcp_pose, title)
        cv2.imwrite(str(output_path), img)


def save_pipeline_state(state: Dict, output_path: Path, step_name: str) -> None:
    """
    Сохраняет состояние pipeline после каждого шага.

    Args:
        state: словарь с данными состояния
        output_path: путь для сохранения
        step_name: название шага
    """
    state_file = output_path / f"pipeline_state_{step_name}.json"

    # Преобразуем numpy массивы в списки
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

    serializable_state = convert_to_serializable(state)

    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_state, f, indent=2, ensure_ascii=False)

    print(f"Состояние сохранено: {state_file}")
