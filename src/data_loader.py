"""Carga e indexación tabular del dataset MVTec AD."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _iter_image_files(folder: Path) -> Iterable[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Carga una imagen desde disco en formato BGR (OpenCV)."""
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    return image


def build_dataset_index(category_dir: str | Path) -> pd.DataFrame:
    """Construye un DataFrame de Pandas con las muestras de train y test de MVTec AD."""
    root = Path(category_dir)
    if not root.exists():
        raise FileNotFoundError(f"No existe el directorio de categoría: {root}")

    records: list[dict] = []
    gt_root = root / "ground_truth"

    for split in ("train", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue

        for img_path in _iter_image_files(split_dir):
            defect_type = img_path.parent.name
            is_defective = defect_type != "good"

            gt_path_str = ""
            if split == "test" and is_defective:
                candidate = gt_root / defect_type / f"{img_path.stem}_mask.png"
                if candidate.exists():
                    gt_path_str = str(candidate)

            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            height, width = (img.shape[0], img.shape[1]) if img is not None else (0, 0)

            records.append(
                {
                    "category": root.name,
                    "split": split,
                    "defect_type": defect_type,
                    "is_defective": is_defective,
                    "label": "defectuosa" if is_defective else "normal",
                    "filename": img_path.name,
                    "filepath": str(img_path),
                    "ground_truth_path": gt_path_str,
                    "width": width,
                    "height": height,
                }
            )

    return pd.DataFrame(records)


def get_dataset_summary(df_index: pd.DataFrame) -> pd.DataFrame:
    """Resume cantidades de imágenes por partición (train/test) y tipo de defecto."""
    if df_index.empty:
        return pd.DataFrame(columns=["split", "defect_type", "label", "count"])
    return (
        df_index.groupby(["split", "defect_type", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["split", "is_defective" if "is_defective" in df_index else "label", "defect_type"]
                     if "is_defective" in df_index else ["split", "label", "defect_type"])
    )


def load_split_images(
    df_index: pd.DataFrame,
    split: str = "train",
    only_good: bool = False,
    limit: int | None = None,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Carga imágenes BGR filtradas por split y condición normal/defectuosa."""
    subset = df_index[df_index["split"] == split].copy()
    if only_good:
        subset = subset[~subset["is_defective"]]
    if limit is not None:
        subset = subset.head(limit)

    images = [load_image_bgr(p) for p in subset["filepath"]]
    return images, subset.reset_index(drop=True)
