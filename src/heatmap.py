"""Generación de mapas de calor para localizar defectos por error de reconstrucción."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

ErrorMetric = Literal["squared", "abs"]


@dataclass
class HeatmapResult:
    """Resultado completo del análisis espacial de error entre imagen original y reconstruida."""

    error_map: np.ndarray        # float32 (H, W)
    heatmap_uint8: np.ndarray    # uint8 (H, W) normalizado [0, 255]
    heatmap_rgb: np.ndarray      # uint8 (H, W, 3) en RGB
    overlay_rgb: np.ndarray      # uint8 (H, W, 3) en RGB
    defect_mask: np.ndarray      # uint8 (H, W) binaria {0, 255}
    mse: float
    mae: float
    max_error: float
    is_defective: bool | None = None


def _to_float01(image: np.ndarray) -> np.ndarray:
    """Normaliza una imagen uint8 o float a rango [0.0, 1.0] en escala de grises 2D."""
    arr = image.astype(np.float32)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def compute_reconstruction_error_map(
    original: np.ndarray,
    reconstructed: np.ndarray,
    metric: ErrorMetric = "squared",
) -> tuple[np.ndarray, float, float]:
    """Calcula el mapa de error píxel a píxel, el MSE y el MAE globales."""
    orig_f = _to_float01(original)
    recon_f = _to_float01(reconstructed)
    if orig_f.shape != recon_f.shape:
        raise ValueError(
            f"Las dimensiones no coinciden: {orig_f.shape} vs {recon_f.shape}"
        )

    diff = np.abs(orig_f - recon_f)
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(diff))
    error_map = (diff ** 2) if metric == "squared" else diff
    return error_map.astype(np.float32), mse, mae


def normalize_error_map(
    error_map: np.ndarray,
    smooth_sigma: float = 1.5,
    percentile_clip: float = 99.5,
) -> np.ndarray:
    """Suaviza el mapa de error y lo escala de forma robusta a [0, 255] uint8."""
    smoothed = error_map.astype(np.float32)
    if smooth_sigma > 0:
        smoothed = cv2.GaussianBlur(smoothed, (0, 0), sigmaX=smooth_sigma)

    upper = float(np.percentile(smoothed, percentile_clip))
    lower = float(smoothed.min())
    if upper <= lower:
        return np.zeros_like(smoothed, dtype=np.uint8)

    norm = np.clip((smoothed - lower) / (upper - lower), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def generate_defect_heatmap(
    original: np.ndarray,
    reconstructed: np.ndarray,
    metric: ErrorMetric = "squared",
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.45,
    smooth_sigma: float = 1.5,
    threshold_mse: float | None = None,
    mask_percentile: float = 92.0,
) -> HeatmapResult:
    """Genera el mapa de calor del defecto, su superposición RGB y la máscara binaria."""
    error_map, mse, mae = compute_reconstruction_error_map(
        original, reconstructed, metric=metric
    )
    heatmap_uint8 = normalize_error_map(error_map, smooth_sigma=smooth_sigma)

    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    orig_u8 = (
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        if original.ndim == 3
        else cv2.cvtColor(
            np.clip(_to_float01(original) * 255.0, 0, 255).astype(np.uint8),
            cv2.COLOR_GRAY2RGB,
        )
    )
    if orig_u8.shape[:2] != heatmap_rgb.shape[:2]:
        orig_u8 = cv2.resize(
            orig_u8, (heatmap_rgb.shape[1], heatmap_rgb.shape[0])
        )

    overlay_rgb = cv2.addWeighted(orig_u8, 1.0 - alpha, heatmap_rgb, alpha, 0.0)

    cutoff = np.percentile(heatmap_uint8, mask_percentile)
    defect_mask = np.where(heatmap_uint8 >= max(cutoff, 30), 255, 0).astype(np.uint8)

    is_defective = (mse > threshold_mse) if threshold_mse is not None else None

    return HeatmapResult(
        error_map=error_map,
        heatmap_uint8=heatmap_uint8,
        heatmap_rgb=heatmap_rgb,
        overlay_rgb=overlay_rgb,
        defect_mask=defect_mask,
        mse=mse,
        mae=mae,
        max_error=float(error_map.max()),
        is_defective=is_defective,
    )
