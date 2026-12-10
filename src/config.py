"""Parametros del proyecto."""

from pathlib import Path

# Rutas
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "video"
RESULTS_DIR = PROJECT_ROOT / "resultados"
CAPTURES_DIR = RESULTS_DIR / "capturas"
CALIBRATION_DIR = RESULTS_DIR / "calibracion"
SWEEP_DIR = RESULTS_DIR / "barrido"
ANNOTATIONS_DIR = PROJECT_ROOT / "anotaciones"

EVENTS_FILENAME = "eventos.csv"
FRAME_DETECTIONS_FILENAME = "detecciones_por_frame.csv"
ANNOTATED_VIDEO_FILENAME = "video_anotado.mp4"
SWEEP_TABLE_FILENAME = "barrido_confianza.csv"
GROUND_TRUTH_PATH = ANNOTATIONS_DIR / "verdad.csv"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

# Modelo y tracking
MODEL_NAME = "yolo11s.pt"  # yolo11m es mejor pero mas lento
# 2 = car, 7 = truck (las camionetas suelen salir como truck)
VEHICLE_CLASS_IDS = (2, 7)
INFERENCE_SIZE = 960
AGNOSTIC_NMS = True
# bajo para no perder autos tapados
CONFIDENCE_THRESHOLD = 0.15
CONFIDENCE_SWEEP = (0.15, 0.30, 0.50)
TRACKER_CONFIG = str(PROJECT_ROOT / "src" / "tracker_trafico.yaml")

# Preprocesamiento
MAX_WIDTH = 1280
USE_BLUR = True
BLUR_KERNEL_SIZE = 3  # impar

# Color
# HSV de OpenCV (H 0-179). Como H min > H max, toma 165-179 y 0-10.
# Desde 165 entra el bordo, y hasta 10 para no agarrar naranjas.
HSV_LOWER = (165, 90, 35)
HSV_UPPER = (10, 255, 255)
RED_PERCENT_THRESHOLD = 13.0
CENTER_ZONE_FRACTION = 0.6
MIN_BOX_SIDE_PX = 16  # px
# solo se usan los frames donde el auto se ve grande
MIN_AREA_FRACTION = 0.4

# Eventos
MIN_FRAMES_FOR_DECISION = 5
AGGREGATION = "median"
AGGREGATION_PERCENTILE = 50
DECISION_RED = "rojo"
DECISION_NOT_RED = "no_rojo"
DECISION_INSUFFICIENT = "insuficiente"

EVENT_COLUMNS = [
    "track_id",
    "frame_inicio",
    "segundo_inicio",
    "frame_fin",
    "segundo_fin",
    "confianza_media",
    "porcentaje_rojo_medio",
    "decision",
]
FRAME_COLUMNS = [
    "frame",
    "segundo",
    "track_id",
    "confianza",
    "porcentaje_rojo",
    "es_rojo",
]
SWEEP_COLUMNS = [
    "confianza",
    "tracks_totales",
    "eventos_rojos",
    "eventos_no_rojos",
    "eventos_insuficientes",
]

# Visualizacion y capturas
COLOR_RED_CAR = (0, 0, 230)
COLOR_OTHER_CAR = (150, 150, 150)
BOX_THICKNESS = 2
FONT_SCALE = 0.5
FONT_THICKNESS = 1
LABEL_PADDING = 3
OUTPUT_VIDEO_CODEC = "mp4v"
MAX_ACCEPTED_CAPTURES = 50
MAX_REJECTED_CAPTURES = 15
CAPTURE_EXTENSION = ".jpg"
PROGRESS_EVERY_FRAMES = 50

# Calibracion HSV
CALIBRATION_WINDOW_NAME = "Calibracion HSV"
CALIBRATION_WAIT_MS = 30
CALIBRATION_QUIT_KEYS = (27, ord("q"))  # ESC o q
HSV_H_MAX = 179
HSV_SV_MAX = 255
CALIBRATION_SWEEP_S_MIN = (70, 100, 130, 160)
CALIBRATION_SWEEP_V_MIN = (30, 50, 80, 110)

# Evaluacion
TOLERANCE_SECONDS = 1.5
GROUND_TRUTH_COLUMN = "segundo"
