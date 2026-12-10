"""YOLO + tracking."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

import config


class DetectorError(Exception):
    pass


@dataclass
class Detection:

    track_id: int
    confidence: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2


class CarTracker:

    def __init__(self, model_name: str = config.MODEL_NAME,
                 confidence: float = config.CONFIDENCE_THRESHOLD):
        self.confidence = confidence
        self.model = self._load_model(model_name)

    @staticmethod
    def _load_model(model_name: str):
        try:
            from ultralytics import YOLO
            return YOLO(model_name)
        except Exception as error:
            raise DetectorError(
                f"No se pudo cargar el modelo '{model_name}': {error}. "
                "Verifica la instalacion de ultralytics y la conexion a internet "
                "(necesaria para la primera descarga del modelo)."
            ) from error

    def track(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.track(
            frame,
            persist=True,
            classes=list(config.VEHICLE_CLASS_IDS),
            imgsz=config.INFERENCE_SIZE,
            agnostic_nms=config.AGNOSTIC_NMS,
            conf=self.confidence,
            tracker=config.TRACKER_CONFIG,
            verbose=False,
        )
        return self._parse_results(results[0])

    @staticmethod
    def _parse_results(result) -> List[Detection]:
        boxes = result.boxes
        # puede no haber IDs todavia
        if boxes is None or boxes.id is None:
            return []
        ids = boxes.id.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coords = boxes.xyxy.cpu().tolist()
        return [
            Detection(track_id=i, confidence=c, box=tuple(b))
            for i, c, b in zip(ids, confidences, coords)
        ]
