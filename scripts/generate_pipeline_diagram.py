"""Genera el diagrama gráfico autocontenido del pipeline de procesamiento."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import load_image_bgr  # noqa: E402
from src.heatmap import generate_defect_heatmap  # noqa: E402
from src.preprocessing import PreprocessConfig, preprocess_image  # noqa: E402


def _find_sample_images(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Busca una muestra normal y una defectuosa de metal_nut (o genera sintéticas)."""
    good_dir = data_dir / "metal_nut" / "train" / "good"
    defect_candidates = list((data_dir / "metal_nut" / "test").glob("scratch/*.png"))
    if not defect_candidates:
        defect_candidates = [
            p for p in (data_dir / "metal_nut" / "test").glob("*/*.png")
            if p.parent.name != "good"
        ]
    good_candidates = list(good_dir.glob("*.png")) if good_dir.exists() else []

    if good_candidates and defect_candidates:
        return load_image_bgr(good_candidates[0]), load_image_bgr(defect_candidates[0])

    # Fallback sintético si aún no se ha descargado el dataset
    base = np.full((256, 256, 3), 180, dtype=np.uint8)
    cv2.circle(base, (128, 128), 85, (110, 110, 110), -1)
    cv2.circle(base, (128, 128), 38, (230, 230, 230), -1)
    defect = base.copy()
    cv2.line(defect, (145, 75), (185, 130), (35, 35, 35), 4)
    return base, defect


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h - 0.032,
        title,
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + 0.018,
        subtitle,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#334155",
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color="#475569",
            lw=2.0,
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=4,
    )


def _embed_image(
    fig: plt.Figure,
    img: np.ndarray,
    rect: list[float],
    cmap: str | None = "gray",
    caption: str = "",
) -> None:
    ax_img = fig.add_axes(rect)
    if img.ndim == 3:
        ax_img.imshow(img)
    else:
        ax_img.imshow(img, cmap=cmap, vmin=0, vmax=255)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for spine in ax_img.spines.values():
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(1.0)
    if caption:
        ax_img.set_xlabel(caption, fontsize=7.5, color="#1E293B", labelpad=3)


def generate_diagram(
    data_dir: Path = ROOT_DIR / "data" / "mvtec_ad",
    output_path: Path = ROOT_DIR / "assets" / "pipeline_diagram.png",
) -> Path:
    """Construye y guarda el diagrama gráfico completo del pipeline."""
    good_bgr, defect_bgr = _find_sample_images(data_dir)

    cfg = PreprocessConfig(
        target_size=(128, 128),
        noise_filter="gaussian",
        kernel_size=5,
        use_clahe=True,
        feature_mode="sobel+lbp",
    )
    steps_good = preprocess_image(good_bgr, cfg)
    steps_defect = preprocess_image(defect_bgr, cfg)

    # Simulamos una reconstrucción normal suavizada para ilustrar el mapa de calor
    # en el diagrama sin depender del modelo PCA entrenado externamente.
    recon_demo = cv2.GaussianBlur(steps_good["clahe"], (5, 5), 0)
    heatmap_res = generate_defect_heatmap(
        steps_defect["clahe"], recon_demo, threshold_mse=0.015
    )

    fig = plt.figure(figsize=(18, 9.5), dpi=200, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Título general
    ax.text(
        0.5,
        0.965,
        "Pipeline de Detección de Defectos Superficiales (Visión por Computador + PCA)",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.932,
        "Flujo de datos: MVTec AD (metal_nut)  →  Preprocesamiento  →  Vectorización NumPy  →  Reconstrucción PCA  →  Mapa de Calor y Decisión",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
    )

    # Fila superior: Adquisición y Preprocesamiento (izq -> der)
    _draw_box(
        ax, 0.03, 0.55, 0.17, 0.33,
        "1. Datos de Entrada",
        "MVTec AD (metal_nut)\nTrain: solo normales (good)\nTest: normales + defectos",
        "#EFF6FF", "#2563EB",
    )
    _draw_box(
        ax, 0.23, 0.55, 0.22, 0.33,
        "2. Preprocesamiento",
        "Grises + Resize (128×128)\nFiltro Gaussiano (5×5)\nEcualización CLAHE",
        "#ECFEFF", "#0891B2",
    )
    _draw_box(
        ax, 0.48, 0.55, 0.23, 0.33,
        "3. Bordes y Texturas",
        "Gradiente Sobel (bordes)\nLBP (textura superficial)\nFusión ponderada",
        "#F0FDF4", "#16A34A",
    )
    _draw_box(
        ax, 0.74, 0.55, 0.23, 0.33,
        "4. Vectorización NumPy",
        "Normalización [0, 1] float32\nVector x ∈ ℝ¹⁶³⁸⁴\nMatriz X ∈ ℝ^(N × 16384)",
        "#FEFCE8", "#CA8A04",
    )

    _draw_arrow(ax, (0.20, 0.715), (0.23, 0.715))
    _draw_arrow(ax, (0.45, 0.715), (0.48, 0.715))
    _draw_arrow(ax, (0.71, 0.715), (0.74, 0.715))

    # Conector de fila superior a fila inferior
    ax.plot([0.855, 0.855, 0.125, 0.125], [0.55, 0.49, 0.49, 0.44], color="#475569", lw=2.0)
    _draw_arrow(ax, (0.125, 0.46), (0.125, 0.43))

    # Fila inferior: PCA -> Reconstrucción -> Mapa de Calor -> Decisión
    _draw_box(
        ax, 0.03, 0.10, 0.21, 0.33,
        "5. Modelo PCA (Solo Normales)",
        "Entrenamiento con X_train\nz = W_kᵀ (x − μ)  [k comp.]\nCaptura subespacio normal",
        "#FAF5FF", "#9333EA",
    )
    _draw_box(
        ax, 0.27, 0.10, 0.21, 0.33,
        "6. Reconstrucción PCA",
        "x̂ = μ + W_k z\nReshape → Imagen Î (128×128)\nNo reconstruye anomalías",
        "#FDF2F8", "#DB2777",
    )
    _draw_box(
        ax, 0.51, 0.10, 0.23, 0.33,
        "7. Mapa de Calor del Defecto",
        "Error espacial E = (I − Î)²\nSuavizado + Colormap JET\nSuperposición sobre pieza",
        "#FFF7ED", "#EA580C",
    )
    _draw_box(
        ax, 0.77, 0.10, 0.20, 0.33,
        "8. Decisión Final (QC)",
        "MSE = mean((I − Î)²)\nSi MSE > τ → DEFECTUOSA\nEvaluación: F1, Recall, AUC",
        "#FEF2F2", "#DC2626",
    )

    _draw_arrow(ax, (0.24, 0.265), (0.27, 0.265))
    _draw_arrow(ax, (0.48, 0.265), (0.51, 0.265))
    _draw_arrow(ax, (0.74, 0.265), (0.77, 0.265))

    # Imágenes reales embebidas en cada bloque
    defect_rgb = cv2.cvtColor(defect_bgr, cv2.COLOR_BGR2RGB)
    _embed_image(fig, defect_rgb, [0.065, 0.64, 0.10, 0.16], cmap=None, caption="Pieza entrada")
    _embed_image(fig, steps_defect["denoised"], [0.245, 0.64, 0.085, 0.16], caption="Gaussiano")
    _embed_image(fig, steps_defect["clahe"], [0.345, 0.64, 0.085, 0.16], caption="CLAHE")
    _embed_image(fig, steps_defect["sobel"], [0.498, 0.64, 0.09, 0.16], caption="Sobel")
    _embed_image(fig, steps_defect["lbp"], [0.602, 0.64, 0.09, 0.16], caption="LBP")

    # Representación visual de matriz en bloque 4
    ax_mat = fig.add_axes([0.775, 0.645, 0.16, 0.15])
    rng = np.random.default_rng(42)
    ax_mat.imshow(rng.uniform(0.1, 0.9, (12, 24)), cmap="viridis", aspect="auto")
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])
    ax_mat.set_xlabel("Matriz X (N × 16384)", fontsize=7.5, color="#1E293B", labelpad=3)

    # Representación visual fila inferior
    _embed_image(fig, steps_good["clahe"], [0.085, 0.19, 0.10, 0.16], caption="Base normal (train)")
    _embed_image(fig, recon_demo, [0.325, 0.19, 0.10, 0.16], caption="Reconstrucción Î")
    _embed_image(fig, heatmap_res.heatmap_rgb, [0.525, 0.19, 0.09, 0.16], cmap=None, caption="Error E")
    _embed_image(fig, heatmap_res.overlay_rgb, [0.635, 0.19, 0.09, 0.16], cmap=None, caption="Overlay")

    # Indicador visual de salida en bloque 8
    ax_qc = fig.add_axes([0.795, 0.20, 0.15, 0.14])
    ax_qc.axis("off")
    ax_qc.add_patch(
        patches.FancyBboxPatch(
            (0.05, 0.55), 0.9, 0.35,
            boxstyle="round,pad=0.04", facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.5
        )
    )
    ax_qc.text(0.5, 0.72, "✓ APROBADA (MSE ≤ τ)", ha="center", va="center", fontsize=8, fontweight="bold", color="#166534")
    ax_qc.add_patch(
        patches.FancyBboxPatch(
            (0.05, 0.08), 0.9, 0.35,
            boxstyle="round,pad=0.04", facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.5
        )
    )
    ax_qc.text(0.5, 0.25, "✗ DEFECTUOSA (MSE > τ)", ha="center", va="center", fontsize=8, fontweight="bold", color="#991B1B")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Diagrama del pipeline guardado en: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_diagram()
