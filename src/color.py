"""Porcentaje de rojo de un recorte."""

from typing import Sequence

import cv2
import numpy as np

import config


def crop_center(image: np.ndarray, fraction: float = config.CENTER_ZONE_FRACTION) -> np.ndarray:
    height, width = image.shape[:2]
    margin = (1.0 - fraction) / 2.0
    x1 = int(width * margin)
    y1 = int(height * margin)
    x2 = max(x1 + 1, int(width * (1.0 - margin)))
    y2 = max(y1 + 1, int(height * (1.0 - margin)))
    return image[y1:y2, x1:x2]


def red_mask(
    bgr_image: np.ndarray,
    lower: Sequence[int] = config.HSV_LOWER,
    upper: Sequence[int] = config.HSV_UPPER,
) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    low = np.array(lower, dtype=np.uint8)
    high = np.array(upper, dtype=np.uint8)
    if low[0] <= high[0]:
        return cv2.inRange(hsv, low, high)
    # el rojo cruza el 0, hay que unir dos rangos
    top = cv2.inRange(hsv, low, np.array((config.HSV_H_MAX, high[1], high[2]), dtype=np.uint8))
    bottom = cv2.inRange(hsv, np.array((0, low[1], low[2]), dtype=np.uint8), high)
    return cv2.bitwise_or(top, bottom)


def red_percentage(
    crop: np.ndarray,
    fraction: float = config.CENTER_ZONE_FRACTION,
    lower: Sequence[int] = config.HSV_LOWER,
    upper: Sequence[int] = config.HSV_UPPER,
) -> float:
    center = crop_center(crop, fraction)
    mask = red_mask(center, lower, upper)
    return 100.0 * float(np.count_nonzero(mask)) / mask.size
