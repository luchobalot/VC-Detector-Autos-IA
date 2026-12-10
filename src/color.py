"""Medicion del porcentaje de pixeles rojos de un recorte en HSV."""

from typing import Sequence

import cv2
import numpy as np

import config


def crop_center(image: np.ndarray, fraction: float = config.CENTER_ZONE_FRACTION) -> np.ndarray:
    """Devuelve la zona central de la imagen (fraccion del alto y del ancho).

    Sirve para evitar medir asfalto, sombras o fondo que quedan en los bordes de la caja.
    """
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
    """Convierte BGR a HSV y devuelve la mascara binaria del rango dado."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    low = np.array(lower, dtype=np.uint8)
    high = np.array(upper, dtype=np.uint8)
    if low[0] <= high[0]:
        return cv2.inRange(hsv, low, high)
    # El tono da la vuelta: se unen los tramos [h_min, 179] y [0, h_max]
    top = cv2.inRange(hsv, low, np.array((config.HSV_H_MAX, high[1], high[2]), dtype=np.uint8))
    bottom = cv2.inRange(hsv, np.array((0, low[1], low[2]), dtype=np.uint8), high)
    return cv2.bitwise_or(top, bottom)


def red_percentage(
    crop: np.ndarray,
    fraction: float = config.CENTER_ZONE_FRACTION,
    lower: Sequence[int] = config.HSV_LOWER,
    upper: Sequence[int] = config.HSV_UPPER,
) -> float:
    """Porcentaje (0-100) de pixeles rojos en la zona central del recorte."""
    center = crop_center(crop, fraction)
    mask = red_mask(center, lower, upper)
    return 100.0 * float(np.count_nonzero(mask)) / mask.size
