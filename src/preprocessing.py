"""Funciones de preprocesamiento, visión por computador y vectorización NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

FeatureMode = Literal["none", "sobel", "lbp", "sobel+lbp"]
NoiseFilter = Literal["none", "gaussian", "median"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuración reproducible del pipeline de preprocesamiento."""

    target_size: tuple[int, int] = (128, 128)  # (width, height)
    noise_filter: NoiseFilter = "gaussian"
    kernel_size: int = 5
    gaussian_sigma: float = 0.0
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: tuple[int, int] = (8, 8)
    feature_mode: FeatureMode = "none"
    sobel_ksize: int = 3
    lbp_radius: int = 1
    lbp_points: int = 8
    lbp_weight: float = 0.35
    sobel_weight: float = 0.35


def _ensure_odd_kernel(ksize: int) -> int:
    k = max(3, int(ksize))
    return k if k % 2 == 1 else k + 1


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen BGR o RGB a escala de grises uint8 (H, W)."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Formato de imagen no soportado: shape={image.shape}")


def resize_image(
    image: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """Redimensiona una imagen a `target_size` = (ancho, alto)."""
    h, w = image.shape[:2]
    target_w, target_h = target_size
    interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def apply_gaussian_blur(
    image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0
) -> np.ndarray:
    """Aplica filtro Gaussiano para reducir ruido de alta frecuencia."""
    k = _ensure_odd_kernel(kernel_size)
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma)


def apply_median_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Aplica filtro de mediana para reducir ruido impulsivo preservando bordes."""
    k = _ensure_odd_kernel(kernel_size)
    return cv2.medianBlur(image, k)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Aplica ecualización adaptativa de histograma limitada por contraste (CLAHE)."""
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def extract_sobel_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Calcula la magnitud del gradiente de Sobel normalizada a [0, 255] uint8."""
    gray = to_grayscale(image)
    k = _ensure_odd_kernel(ksize)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.hypot(gx, gy)
    max_val = mag.max()
    if max_val > 0:
        mag = (mag / max_val) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)


def extract_lbp_features(
    image: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
    method: str = "uniform",
) -> np.ndarray:
    """Extrae mapa de textura Local Binary Patterns (LBP) normalizado a [0, 255] uint8."""
    gray = to_grayscale(image)
    lbp = local_binary_pattern(gray, P=n_points, R=radius, method=method)
    max_val = lbp.max()
    if max_val > 0:
        lbp = (lbp / max_val) * 255.0
    return np.clip(lbp, 0, 255).astype(np.uint8)


def _blend_features(
    base: np.ndarray,
    sobel: np.ndarray | None,
    lbp: np.ndarray | None,
    sobel_weight: float,
    lbp_weight: float,
) -> np.ndarray:
    """Combina intensidad normalizada con mapas de bordes/textura."""
    base_f = base.astype(np.float32)
    if sobel is not None and lbp is not None:
        w_base = max(0.0, 1.0 - sobel_weight - lbp_weight)
        combined = w_base * base_f + sobel_weight * sobel + lbp_weight * lbp
    elif sobel is not None:
        w_base = max(0.0, 1.0 - sobel_weight)
        combined = w_base * base_f + sobel_weight * sobel
    elif lbp is not None:
        w_base = max(0.0, 1.0 - lbp_weight)
        combined = w_base * base_f + lbp_weight * lbp
    else:
        combined = base_f
    return np.clip(combined, 0, 255).astype(np.uint8)


def preprocess_image(
    image: np.ndarray, config: PreprocessConfig | None = None
) -> dict[str, np.ndarray]:
    """Ejecuta el pipeline completo y retorna cada etapa intermedia + resultado final."""
    cfg = config or PreprocessConfig()
    steps: dict[str, np.ndarray] = {"original": image.copy()}

    gray = to_grayscale(image)
    steps["grayscale"] = gray

    resized = resize_image(gray, cfg.target_size)
    steps["resized"] = resized

    if cfg.noise_filter == "gaussian":
        denoised = apply_gaussian_blur(resized, cfg.kernel_size, cfg.gaussian_sigma)
    elif cfg.noise_filter == "median":
        denoised = apply_median_blur(resized, cfg.kernel_size)
    else:
        denoised = resized
    steps["denoised"] = denoised

    enhanced = (
        apply_clahe(denoised, cfg.clahe_clip_limit, cfg.clahe_grid_size)
        if cfg.use_clahe
        else denoised
    )
    steps["clahe"] = enhanced

    sobel_map: np.ndarray | None = None
    lbp_map: np.ndarray | None = None

    if cfg.feature_mode in ("sobel", "sobel+lbp"):
        sobel_map = extract_sobel_edges(enhanced, ksize=cfg.sobel_ksize)
        steps["sobel"] = sobel_map

    if cfg.feature_mode in ("lbp", "sobel+lbp"):
        lbp_map = extract_lbp_features(
            enhanced, radius=cfg.lbp_radius, n_points=cfg.lbp_points
        )
        steps["lbp"] = lbp_map

    final_img = _blend_features(
        enhanced, sobel_map, lbp_map, cfg.sobel_weight, cfg.lbp_weight
    )
    steps["final"] = final_img
    return steps


def image_to_vector(image: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Aplana una imagen 2D (H, W) en un vector 1D NumPy float32."""
    vec = image.astype(np.float32).ravel()
    if normalize:
        vec = vec / 255.0
    return vec


def vector_to_image(
    vector: np.ndarray, image_shape: tuple[int, int], denormalize: bool = True
) -> np.ndarray:
    """Reconstruye una matriz 2D (H, W) desde un vector 1D NumPy."""
    img = vector.reshape(image_shape).astype(np.float32)
    if denormalize:
        img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    return img


def images_to_matrix(
    images: list[np.ndarray], config: PreprocessConfig | None = None
) -> np.ndarray:
    """Preprocesa una lista de imágenes y las apila en una matriz (N, H*W) para PCA."""
    cfg = config or PreprocessConfig()
    vectors = [
        image_to_vector(preprocess_image(img, cfg)["final"], normalize=True)
        for img in images
    ]
    if not vectors:
        w, h = cfg.target_size
        return np.empty((0, w * h), dtype=np.float32)
    return np.vstack(vectors)
