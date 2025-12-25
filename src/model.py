"""
Модуль для работы с моделью детектирования калибровочной пластины.
Использует YOLOv8 для сегментации.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from ultralytics import YOLO

from src.config import (
    MODEL_NAME, CUSTOM_MODEL_PATH, CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD, IMAGE_SIZE
)
from src.utils import check_model_exists


class PlateDetector:
    """Класс для детектирования калибровочной пластины с использованием YOLO."""

    def __init__(self, model_path: Optional[Path] = None,
                 confidence_threshold: float = CONFIDENCE_THRESHOLD,
                 iou_threshold: float = IOU_THRESHOLD):
        """
        Инициализация детектора.

        Args:
            model_path: Путь к обученной модели (если None, используется претрейн)
            confidence_threshold: Минимальная уверенность детекции
            iou_threshold: Порог IoU для NMS
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if model_path and check_model_exists(Path(model_path)):
            self.load_model(model_path)
        else:
            print(f"Custom model not found. Use pretrained {MODEL_NAME}")
            self.model = YOLO(MODEL_NAME)

        print(f"Using device: {self.device}")

    def load_model(self, model_path: Path):
        """
        Загружает обученную модель.

        Args:
            model_path: Путь к файлу модели
        """
        try:
            self.model = YOLO(str(model_path))
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"Loading pretrained {MODEL_NAME} instead")
            self.model = YOLO(MODEL_NAME)

    def save_model(self, save_path: Path):
        """
        Сохраняет модель.

        Args:
            save_path: Путь для сохранения
        """
        if self.model is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(save_path))
            print(f"Model saved to {save_path}")

    def train(self, data_yaml: str, epochs: int, batch_size: int,
              image_size: int, learning_rate: float,
              patience: int = 20, **kwargs) -> Dict:
        """
        Обучает модель на датасете.

        YOLOv8 использует следующие компоненты:
        1. Backbone: CSPDarknet для извлечения признаков
        2. Neck: PANet для слияния признаков разных уровней
        3. Head: Detection + Segmentation heads

        Функция потерь YOLO:
        L = λ_box * L_box + λ_cls * L_cls + λ_obj * L_obj + λ_seg * L_seg

        Где:
        - L_box: потери локализации (CIoU loss)
        - L_cls: потери классификации (BCE loss)
        - L_obj: потери objectness (BCE loss)
        - L_seg: потери сегментации (BCE + Dice loss)

        Args:
            data_yaml: Путь к YAML конфигурации датасета
            epochs: Количество эпох
            batch_size: Размер батча
            image_size: Размер изображения
            learning_rate: Learning rate
            patience: Количество эпох без улучшения для early stopping
            **kwargs: Дополнительные параметры для YOLO

        Returns:
            Словарь с результатами обучения
        """
        if self.model is None:
            raise ValueError("Model not initialized")

        print(f"\nStarting training:")
        print(f"  Data config: {data_yaml}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Image size: {image_size}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Device: {self.device}")

        # Обучаем модель
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            lr0=learning_rate,
            patience=patience,
            device=self.device,
            project=str(CUSTOM_MODEL_PATH.parent),
            name='plate_detector',
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',
            verbose=True,
            **kwargs
        )

        # Сохраняем лучшую модель
        best_model_path = Path(results.save_dir) / "weights" / "best.pt"
        if best_model_path.exists():
            self.model = YOLO(str(best_model_path))
            self.save_model(CUSTOM_MODEL_PATH)

        training_results = {
            'save_dir': str(results.save_dir),
            'best_model': str(best_model_path) if best_model_path.exists() else None,
            'epochs_trained': epochs
        }

        return training_results

    def predict(self, image: np.ndarray,
                return_masks: bool = True) -> List[Dict]:
        """
        Выполняет детекцию на изображении.

        YOLO inference pipeline:
        1. Preprocessing: resize, normalize
        2. Forward pass через сеть
        3. Postprocessing: NMS, threshold filtering
        4. Mask decoding (для сегментации)

        Args:
            image: Входное изображение (BGR)
            return_masks: Возвращать ли маски сегментации

        Returns:
            Список детекций, каждая содержит:
            - bbox: [x1, y1, x2, y2]
            - confidence: уверенность детекции
            - class_id: ID класса
            - mask: маска сегментации (если return_masks=True)
        """
        if self.model is None:
            raise ValueError("Model not initialized")

        # Выполняем детекцию
        results = self.model.predict(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes
            masks = result.masks if return_masks and hasattr(result, 'masks') else None

            if boxes is None:
                continue

            for i in range(len(boxes)):
                detection = {
                    'bbox': boxes.xyxy[i].cpu().numpy().tolist(),
                    'confidence': float(boxes.conf[i].cpu().numpy()),
                    'class_id': int(boxes.cls[i].cpu().numpy()),
                }

                if masks is not None and i < len(masks):
                    # Получаем маску и приводим к размеру исходного изображения
                    mask = masks.data[i].cpu().numpy()
                    # Resize mask to original image size
                    h, w = image.shape[:2]
                    mask_resized = torch.nn.functional.interpolate(
                        torch.from_numpy(mask).unsqueeze(0).unsqueeze(0),
                        size=(h, w),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze().numpy()

                    detection['mask'] = (mask_resized > 0.5).astype(np.uint8)

                detections.append(detection)

        return detections

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Dict]]:
        """
        Выполняет детекцию на батче изображений.

        Args:
            images: Список изображений

        Returns:
            Список детекций для каждого изображения
        """
        if self.model is None:
            raise ValueError("Model not initialized")

        results = self.model.predict(
            images,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        batch_detections = []
        for result in results:
            detections = self._process_result(result)
            batch_detections.append(detections)

        return batch_detections

    def _process_result(self, result) -> List[Dict]:
        """
        Обрабатывает результат детекции.

        Args:
            result: Результат от YOLO

        Returns:
            Список детекций
        """
        detections = []
        boxes = result.boxes
        masks = result.masks if hasattr(result, 'masks') else None

        if boxes is None:
            return detections

        for i in range(len(boxes)):
            detection = {
                'bbox': boxes.xyxy[i].cpu().numpy().tolist(),
                'confidence': float(boxes.conf[i].cpu().numpy()),
                'class_id': int(boxes.cls[i].cpu().numpy()),
            }

            if masks is not None and i < len(masks):
                detection['mask'] = masks.data[i].cpu().numpy()

            detections.append(detection)

        return detections

    def validate(self, data_yaml: str) -> Dict:
        """
        Валидирует модель на тестовом наборе.

        Метрики YOLO:
        - Precision: TP / (TP + FP)
        - Recall: TP / (TP + FN)
        - mAP@0.5: mean Average Precision при IoU=0.5
        - mAP@0.5:0.95: mAP усредненный по IoU от 0.5 до 0.95

        Args:
            data_yaml: Путь к YAML конфигурации датасета

        Returns:
            Словарь с метриками
        """
        if self.model is None:
            raise ValueError("Model not initialized")

        results = self.model.val(data=data_yaml, device=self.device)

        metrics = {
            'mAP_50': float(results.box.map50) if hasattr(results.box, 'map50') else 0.0,
            'mAP_50_95': float(results.box.map) if hasattr(results.box, 'map') else 0.0,
            'precision': float(results.box.mp) if hasattr(results.box, 'mp') else 0.0,
            'recall': float(results.box.mr) if hasattr(results.box, 'mr') else 0.0,
        }

        return metrics

    def export_onnx(self, export_path: Path):
        """
        Экспортирует модель в формат ONNX для оптимизированного inference.

        Args:
            export_path: Путь для сохранения ONNX модели
        """
        if self.model is None:
            raise ValueError("Model not initialized")

        export_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.export(format='onnx', dynamic=True)
        print(f"Model exported to ONNX format")

    def get_model_info(self) -> Dict:
        """
        Возвращает информацию о модели.

        Returns:
            Словарь с информацией о модели
        """
        if self.model is None:
            return {'status': 'not initialized'}

        info = {
            'status': 'initialized',
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'model_type': type(self.model).__name__,
        }

        return info
