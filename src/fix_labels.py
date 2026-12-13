"""Aplica las correcciones hechas a mano sobre el borrador y escribe las etiquetas."""

import cv2
import pandas as pd

import config
from make_dataset import CLASSES, DATASET_DIR

CORRECTIONS = config.ANNOTATIONS_DIR / "correcciones_dataset.csv"
KEY = ["imagen", "x1", "y1", "x2", "y2"]


def main():
    draft = pd.read_csv(DATASET_DIR / "borrador.csv")
    fixes = pd.read_csv(CORRECTIONS)
    split_by_image = dict(zip(draft.imagen, draft.split))

    removed = set(fixes[fixes.accion == "borrar"][KEY].itertuples(index=False, name=None))
    keep = [row not in removed for row in draft[KEY].itertuples(index=False, name=None)]
    missing = len(removed) - (len(keep) - sum(keep))
    if missing:
        print(f"Aviso: {missing} cajas a borrar no coinciden con el borrador")
    added = fixes[fixes.accion == "agregar"].copy()
    added = added[added.imagen.isin(split_by_image)]
    added["split"] = added.imagen.map(split_by_image)
    final = pd.concat([draft[keep], added])[["split", *KEY, "clase"]]

    for (split, name), boxes in final.groupby(["split", "imagen"]):
        height, width = cv2.imread(str(DATASET_DIR / "images" / split / f"{name}.jpg")).shape[:2]
        lines = [f"{int(b.clase)} {(b.x1 + b.x2) / 2 / width:.6f} {(b.y1 + b.y2) / 2 / height:.6f} "
                 f"{(b.x2 - b.x1) / width:.6f} {(b.y2 - b.y1) / height:.6f}"
                 for b in boxes.itertuples()]
        (DATASET_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines))

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (DATASET_DIR / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    final.sort_values(["split", "imagen"]).to_csv(DATASET_DIR / "etiquetas.csv", index=False)
    print(final.groupby(["split", "clase"]).size().to_string())


if __name__ == "__main__":
    main()
