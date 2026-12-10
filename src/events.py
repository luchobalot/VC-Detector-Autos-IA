"""Arma un evento por cada auto seguido."""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

import config


@dataclass
class Observation:

    frame: int
    second: float
    confidence: float
    red_percent: float
    area: float


@dataclass
class TrackHistory:

    observations: List[Observation] = field(default_factory=list)


def aggregate(values: List[float], method: str = config.AGGREGATION) -> float:
    if method == "median":
        return float(np.median(values))
    if method == "mean":
        return float(np.mean(values))
    if method == "percentile":
        return float(np.percentile(values, config.AGGREGATION_PERCENTILE))
    raise ValueError(f"Metodo de agregacion desconocido: {method}")


def reliable_percents(observations: List[Observation]) -> List[float]:
    minimum = config.MIN_AREA_FRACTION * max(o.area for o in observations)
    return [o.red_percent for o in observations if o.area >= minimum]


class EventBuilder:

    def __init__(
        self,
        red_threshold: float = config.RED_PERCENT_THRESHOLD,
        min_frames: int = config.MIN_FRAMES_FOR_DECISION,
        method: str = config.AGGREGATION,
    ):
        self.red_threshold = red_threshold
        self.min_frames = min_frames
        self.method = method
        self.tracks: Dict[int, TrackHistory] = {}

    def add(self, track_id: int, observation: Observation) -> None:
        self.tracks.setdefault(track_id, TrackHistory()).observations.append(observation)

    def running_percent(self, track_id: int) -> float:
        values = reliable_percents(self.tracks[track_id].observations)
        return aggregate(values, self.method)

    def is_red_so_far(self, track_id: int) -> bool:
        return self.running_percent(track_id) >= self.red_threshold

    def _decide(self, history: TrackHistory, percent: float) -> str:
        if len(history.observations) < self.min_frames:
            return config.DECISION_INSUFFICIENT
        if percent >= self.red_threshold:
            return config.DECISION_RED
        return config.DECISION_NOT_RED

    def _build_event(self, track_id: int, history: TrackHistory) -> dict:
        obs = history.observations
        percent = aggregate(reliable_percents(obs), self.method)
        return {
            "track_id": track_id,
            "frame_inicio": obs[0].frame,
            "segundo_inicio": round(obs[0].second, 3),
            "frame_fin": obs[-1].frame,
            "segundo_fin": round(obs[-1].second, 3),
            "confianza_media": round(float(np.mean([o.confidence for o in obs])), 4),
            "porcentaje_rojo_medio": round(percent, 2),
            "decision": self._decide(history, percent),
        }

    def build_events(self) -> List[dict]:
        events = [self._build_event(tid, h) for tid, h in self.tracks.items()]
        return sorted(events, key=lambda e: (e["frame_inicio"], e["track_id"]))
