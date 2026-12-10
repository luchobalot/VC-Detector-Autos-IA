"""Cajas en el video y capturas."""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import config


def draw_detection(
    frame: np.ndarray,
    box: Tuple[float, float, float, float],
    track_id: int,
    red_percent: float,
    is_red: bool,
) -> None:
    color = config.COLOR_RED_CAR if is_red else config.COLOR_OTHER_CAR
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

    label = f"ID {track_id} {red_percent:.0f}%"
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.FONT_THICKNESS
    )
    pad = config.LABEL_PADDING
    top = max(0, y1 - text_h - baseline - 2 * pad)
    # fondo para que se lea el texto
    cv2.rectangle(frame, (x1, top), (x1 + text_w + 2 * pad, top + text_h + baseline + 2 * pad),
                  color, -1)
    cv2.putText(frame, label, (x1 + pad, top + text_h + pad), cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE, (255, 255, 255), config.FONT_THICKNESS, cv2.LINE_AA)


class CaptureCollector:

    def __init__(self):
        self._best: Dict[int, Tuple[float, np.ndarray]] = {}

    def update(self, track_id: int, crop: np.ndarray, confidence: float) -> None:
        score = confidence * crop.shape[0] * crop.shape[1]
        current = self._best.get(track_id)
        if current is None or score > current[0]:
            self._best[track_id] = (score, crop.copy())

    @staticmethod
    def _clear_old_captures(output_dir: Path) -> None:
        for old in output_dir.glob(f"*{config.CAPTURE_EXTENSION}"):
            old.unlink()

    def _select(self, events: List[dict], decision: str, limit: int) -> List[dict]:
        chosen = [e for e in events if e["decision"] == decision and e["track_id"] in self._best]
        return chosen[:limit]

    def save(self, events: List[dict], output_dir: Path) -> int:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._clear_old_captures(output_dir)
        saved = 0
        groups = (
            ("aceptado", config.DECISION_RED, config.MAX_ACCEPTED_CAPTURES),
            ("descartado", config.DECISION_NOT_RED, config.MAX_REJECTED_CAPTURES),
        )
        for prefix, decision, limit in groups:
            for event in self._select(events, decision, limit):
                track_id = event["track_id"]
                percent = event["porcentaje_rojo_medio"]
                name = f"{prefix}_id{track_id}_rojo{percent:.1f}{config.CAPTURE_EXTENSION}"
                cv2.imwrite(str(output_dir / name), self._best[track_id][1])
                saved += 1
        return saved
