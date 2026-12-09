"""Pestañas de Introducción y Metodología para la aplicación Streamlit."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import build_dataset_index, get_dataset_summary, load_image_bgr
from src.heatmap import generate_defect_heatmap
from src.preprocessing import PreprocessConfig, image_to_vector, preprocess_image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "mvtec_ad" / "metal_nut"
INDEX_CSV = ROOT_DIR / "data" / "processed" / "metal_nut_index.csv"
PIPELINE_IMG = ROOT_DIR / "assets" / "pipeline_diagram.png"


@st.cache_data(show_spinner=False)
def _load_index() -> pd.DataFrame:
    if INDEX_CSV.exists():
        return pd.read_csv(INDEX_CSV)
    if DATA_DIR.exists():
        return build_dataset_index(DATA_DIR)
    return pd.DataFrame()


def render_introduction_tab() -> None:
    """Renderiza la pestaña de Introducción: problema, motivación, objetivos y datos."""
    st.header("1. Introducción y Contextualización del Problema")

    st.markdown(
        """
        ### Descripción del Problema
        En los procesos de **control de calidad industrial**, la inspección visual manual de piezas
        (para detectar grietas, rayas, abolladuras o deformaciones) es lenta, costosa y propensa a la
        fatiga o subjetividad del operario.

        Por otro lado, entrenar modelos supervisados tradicionales de clasificación presenta un obstáculo
        práctico muy común en la industria: **se dispone de abundantes imágenes de piezas en buen estado,
        pero muy pocos ejemplos de cada tipo de defecto posible** (y constantemente pueden aparecer fallas nuevas).
        """
    )

    col_obj, col_mot = st.columns(2)
    with col_obj:
        st.info(
            """
            **Objetivos del Proyecto**
            1. Implementar un sistema de detección de piezas falladas entrenando **únicamente** con imágenes normales.
            2. Comparar el impacto de distintos filtros de preprocesamiento y del número de componentes principales ($k$).
            3. Generar **mapas de calor** que localicen espacialmente la zona exacta del defecto.
            4. Construir una aplicación interactiva en **Streamlit** para probar el modelo y comunicar resultados.
            """
        )
    with col_mot:
        st.success(
            """
            **Enfoque Propuesto (Visión por Computador + PCA)**
            - Aprender el subespacio visual de las piezas **sanas** mediante Análisis de Componentes Principales (PCA).
            - Al proyectar y reconstruir una pieza nueva, las regiones normales se recuperan con fidelidad, mientras que
              los **defectos generan un alto error de reconstrucción (MSE)** localizado.
            """
        )

    st.divider()
    st.subheader("Procedencia y Estructura de los Datos: MVTec Anomaly Detection Dataset")
    st.markdown(
        """
        Utilizamos el benchmark industrial **MVTec AD** (*MVTec Anomaly Detection Dataset*, disponible en Kaggle
        y repositorio oficial de MVTec), enfocándonos en la categoría **`metal_nut`** (tuercas metálicas industriales).
        Su estructura está diseñada específicamente para aprendizaje no supervisado / *one-class*:
        - **Entrenamiento (`train/good`)**: únicamente piezas libres de defectos.
        - **Prueba (`test/`)**: piezas normales (`good`) y piezas con defectos reales etiquetados por tipo
          (`bent`, `color`, `flip`, `scratch`), además de máscaras `ground_truth` para validación espacial.
        """
    )

    df_index = _load_index()
    if df_index.empty:
        st.warning(
            "No se encontraron imágenes locales en `data/mvtec_ad/metal_nut`. "
            "Ejecute `python scripts/download_mvtec.py` para descargar y preparar el dataset."
        )
        return

    summary = get_dataset_summary(df_index)
    col_tbl, col_metrics = st.columns([2, 1])
    with col_tbl:
        st.dataframe(summary, use_container_width=True, hide_index=True)
    with col_metrics:
        total_train = int((df_index["split"] == "train").sum())
        total_test_ok = int(((df_index["split"] == "test") & (~df_index["is_defective"])).sum())
        total_test_bad = int(((df_index["split"] == "test") & (df_index["is_defective"])).sum())
        st.metric("Imágenes Train (Solo Normales)", total_train)
        st.metric("Imágenes Test (Normales)", total_test_ok)
        st.metric("Imágenes Test (Defectuosas)", total_test_bad)

    st.markdown("#### Galería de Muestras del Dataset (`metal_nut`)")
    defect_types = ["good"] + sorted(
        d for d in df_index["defect_type"].unique() if d != "good"
    )
    cols = st.columns(len(defect_types))
    for col, dtype in zip(cols, defect_types):
        sample_row = df_index[df_index["defect_type"] == dtype].iloc[0]
        img_rgb = cv2.cvtColor(load_image_bgr(sample_row["filepath"]), cv2.COLOR_BGR2RGB)
        col.image(img_rgb, caption=f"{dtype} ({sample_row['split']})", use_container_width=True)


def render_methodology_tab() -> None:
    """Renderiza la pestaña de Metodología, Diagrama de Pipeline y Explorador de Filtros."""
    st.header("2. Metodología, Visión por Computador y Pipeline")

    st.subheader("Diagrama Gráfico del Flujo de Procesamiento (Pipeline)")
    if PIPELINE_IMG.exists():
        st.image(
            str(PIPELINE_IMG),
            caption="Pipeline completo: desde MVTec AD hasta mapa de calor y control de calidad.",
            use_container_width=True,
        )
    else:
        st.info(
            "El diagrama del pipeline aún no ha sido generado. "
            "Ejecute `python scripts/generate_pipeline_diagram.py`."
        )

    st.divider()
    st.subheader("Descripción y Justificación de Técnicas")

    with st.expander("1) Preprocesamiento Espacial y Reducción de Ruido", expanded=True):
        st.markdown(
            """
            - **Escala de grises (`to_grayscale`)**: reduce de 3 canales RGB a 1 canal de luminancia,
              disminuyendo el costo computacional del PCA a un tercio y priorizando geometría y textura.
            - **Redimensionamiento uniforme (`resize_image`, 128×128)**: garantiza vectores de igual dimensión
              ($128 \\times 128 = 16.384$ características) para construir la matriz $\\mathbf{X} \\in \\mathbb{R}^{N \\times D}$.
            - **Filtro Gaussiano / Mediana (`apply_gaussian_blur` / `apply_median_blur`)**: atenúa ruido
              de alta frecuencia del sensor industrial para evitar falsos positivos en la reconstrucción.
            - **CLAHE (`apply_clahe`)**: ecualización adaptativa limitada por contraste que compensa variaciones
              locales de iluminación sin saturar reflejos metálicos.
            """
        )

    with st.expander("2) Extracción de Bordes/Texturas y Vectorización NumPy"):
        st.markdown(
            """
            - **Operador de Sobel (`extract_sobel_edges`)**: resalta discontinuidades y bordes finos como grietas o rayas (`scratch`).
            - **Local Binary Patterns (`extract_lbp_features`)**: descriptor local de micro-textura robusto a cambios monotónicos de luz.
            - **Vectorización NumPy (`image_to_vector` / `images_to_matrix`)**: convierte cada imagen 2D $(H, W)$ en un vector
              normalizado $\\mathbf{x} \\in [0, 1]^{H \\cdot W}$ (`float32`), apilado en matrices para análisis numérico y PCA.
            """
        )

    with st.expander("3) PCA y Generación del Mapa de Calor del Defecto"):
        st.markdown(
            """
            - **PCA sobre piezas normales**: se ajusta exclusivamente con `train/good` para capturar la variabilidad normal en $k$ componentes.
            - **Error de reconstrucción espacial (`generate_defect_heatmap`)**: se calcula $E(y,x) = (I(y,x) - \\hat{I}(y,x))^2$,
              se suaviza con un kernel Gaussiano para eliminar ruido puntual, se normaliza por percentil y se aplica un mapa de color
              (`COLORMAP_JET`) superpuesto sobre la pieza original, destacando la ubicación exacta de la anomalía.
            """
        )

    st.divider()
    st.subheader("Explorador Interactivo de Filtros y Preprocesamiento")
    df_index = _load_index()
    if df_index.empty:
        st.warning("Descargue el dataset para probar los filtros sobre imágenes reales.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        defect_choice = st.selectbox(
            "Tipo de muestra",
            options=sorted(df_index["defect_type"].unique()),
            index=0,
        )
    with c2:
        noise_filter = st.selectbox("Filtro de ruido", ["gaussian", "median", "none"])
    with c3:
        use_clahe = st.checkbox("Aplicar CLAHE", value=True)
    with c4:
        feature_mode = st.selectbox("Bordes / Textura", ["none", "sobel", "lbp", "sobel+lbp"])

    filtered_df = df_index[df_index["defect_type"] == defect_choice].reset_index(drop=True)
    sample_idx = st.slider(
        "Índice de imagen", 0, max(0, len(filtered_df) - 1), 0
    )
    sample_path = filtered_df.loc[sample_idx, "filepath"]
    img_bgr = load_image_bgr(sample_path)

    cfg = PreprocessConfig(
        target_size=(128, 128),
        noise_filter=noise_filter,  # type: ignore[arg-type]
        kernel_size=5,
        use_clahe=use_clahe,
        feature_mode=feature_mode,  # type: ignore[arg-type]
    )
    steps = preprocess_image(img_bgr, cfg)
    vec = image_to_vector(steps["final"], normalize=True)

    st.caption(
        f"Archivo: `{Path(sample_path).name}` | Vector NumPy resultante: `shape={vec.shape}`, "
        f"`dtype={vec.dtype}`, rango `[{vec.min():.3f}, {vec.max():.3f}]`"
    )

    display_keys = ["original", "grayscale", "denoised", "clahe"]
    if "sobel" in steps:
        display_keys.append("sobel")
    if "lbp" in steps:
        display_keys.append("lbp")
    display_keys.append("final")

    img_cols = st.columns(len(display_keys))
    for col, key in zip(img_cols, display_keys):
        arr = steps[key]
        if key == "original":
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        col.image(arr, caption=key.upper(), use_container_width=True)

    # Demostración de mapa de calor comparando con una referencia normal suavizada
    good_row = df_index[df_index["defect_type"] == "good"].iloc[0]
    good_ref = preprocess_image(load_image_bgr(good_row["filepath"]), cfg)["final"]
    hm = generate_defect_heatmap(steps["final"], good_ref, threshold_mse=0.02)

    st.markdown("#### Vista Previa: Función de Mapa de Calor (Comparación Referencial)")
    h1, h2, h3, h4 = st.columns(4)
    h1.image(steps["final"], caption="Entrada Preprocesada", use_container_width=True)
    h2.image(good_ref, caption="Referencia Normal", use_container_width=True)
    h3.image(hm.heatmap_rgb, caption=f"Mapa de Calor (MSE={hm.mse:.4f})", use_container_width=True)
    h4.image(hm.overlay_rgb, caption="Superposición sobre Pieza", use_container_width=True)
