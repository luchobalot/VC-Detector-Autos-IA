"""Arma el borrador del dataset: un frame por segundo con las cajas en formato YOLO."""

import csv

import cv2

import color
import config
import video_io

DATASET_DIR = config.PROJECT_ROOT / "dataset"
CLASSES = ["auto_rojo", "otro_vehiculo"]
# tramos en segundos. Se corta por tiempo para que un auto no quede en dos grupos,
# los tramos se eligieron para que train tenga la mayoria de los autos rojos
SPLITS = {"test": [(0, 93)], "val": [(121, 166)], "train": [(93, 121), (166, 251)]}
CUTS = (93, 121, 166, 251)
MARGIN = 1  # segundos que se descartan en cada corte
MASK_HEIGHT = 140  # arriba de esta fila los autos son demasiado chicos
MIN_BOTTOM = 170
VEHICLES = [2, 5, 7]  # car, bus, truck


def split_of(second):
    if any(cut - MARGIN <= second < cut + MARGIN for cut in CUTS):
        return None
    for name, ranges in SPLITS.items():
        if any(start <= second < end for start, end in ranges):
            return name
    return None


def main():
    from ultralytics import YOLO

    model = YOLO(config.MODEL_NAME)
    capture, info = video_io.open_video(video_io.find_default_video())
    step = int(round(info.fps))
    index_rows = []

    for index, frame in video_io.iter_frames(capture):
        if index % step:
            continue
        second = index // step
        split = split_of(second)
        if split is None:
            continue

        frame[:MASK_HEIGHT] = 114
        result = model.predict(frame, imgsz=1280, conf=0.25, classes=VEHICLES,
                               agnostic_nms=True, verbose=False)[0]
        height, width = frame.shape[:2]
        name = f"seg_{second:03d}"
        lines = []
        boxes = [b for b in result.boxes.xyxy.tolist() if b[3] >= MIN_BOTTOM]
        for number, (x1, y1, x2, y2) in enumerate(sorted(boxes)):
            y1 = max(y1, MASK_HEIGHT)
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            percent = color.red_percentage(crop)
            label = 0 if percent >= config.RED_PERCENT_THRESHOLD else 1
            lines.append(f"{label} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                         f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
            index_rows.append([split, name, number, round(x1), round(y1), round(x2), round(y2),
                               label, round(percent, 1)])

        for kind, ext in (("images", "jpg"), ("labels", "txt")):
            (DATASET_DIR / kind / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DATASET_DIR / "images" / split / f"{name}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        (DATASET_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines))

    capture.release()
    with open(DATASET_DIR / "borrador.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "imagen", "caja", "x1", "y1", "x2", "y2", "clase", "rojo_pct"])
        writer.writerows(index_rows)
    print(f"{len(index_rows)} cajas")


if __name__ == "__main__":
    main()
