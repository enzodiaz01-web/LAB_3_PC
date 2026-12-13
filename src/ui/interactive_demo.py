"""Pestaña de demo interactiva: subir/elegir una pieza, mover k y umbral, ver el veredicto."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import build_dataset_index, load_image_bgr
from src.inference import FINAL_MODEL_PATH, analyze_image, load_final_model
from src.metrics import classification_metrics
from src.pca_model import PCAAnomalyDetector
from src.preprocessing import image_to_vector, preprocess_image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "mvtec_ad" / "metal_nut"
DISPLAY_SIZE = 384  # lado (px) con el que se muestran las imágenes


# --------------------------------------------------------------------------- #
# Carga de recursos (cacheados para que mover un slider sea instantáneo)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Cargando modelo PCA...")
def _load_model(path: str) -> PCAAnomalyDetector:
    return load_final_model(path)


@st.cache_data(show_spinner=False)
def _test_index(data_dir: str) -> pd.DataFrame:
    df = build_dataset_index(data_dir)
    if df.empty:
        return df
    return df[df["split"] == "test"].reset_index(drop=True)


@st.cache_data(show_spinner="Procesando el set de test...")
def _test_matrix(data_dir: str, model_path: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Preprocesa todo el set de test una sola vez (matriz N x D lista para el PCA)."""
    model = _load_model(model_path)
    df = _test_index(data_dir)
    rows = [
        image_to_vector(preprocess_image(load_image_bgr(p), model.preprocess_config)["final"])
        for p in df["filepath"]
    ]
    return np.vstack(rows), df


@st.cache_data(show_spinner=False)
def _test_errors(data_dir: str, model_path: str, k: int) -> np.ndarray:
    """MSE de cada imagen de test para un k dado (no depende del umbral)."""
    model = _load_model(model_path)
    X, _ = _test_matrix(data_dir, model_path)
    return model.reconstruction_errors(X, k)


# --------------------------------------------------------------------------- #
# Utilidades de visualización
# --------------------------------------------------------------------------- #
def _show(image: np.ndarray, caption: str) -> None:
    """Muestra una imagen (gris o RGB) ampliada a un tamaño cómodo."""
    big = cv2.resize(image, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_CUBIC)
    st.image(big, caption=caption, clamp=True)


def _bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _decode_upload(uploaded) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _threshold_bounds(model: PCAAnomalyDetector) -> tuple[float, float]:
    """Rango del slider de umbral (en unidades de 1e-3 de MSE)."""
    values = list(model.thresholds_.values())
    return 0.1, round(max(values) * 1000.0 * 1.4, 1)


# --------------------------------------------------------------------------- #
# Secciones de la pestaña
# --------------------------------------------------------------------------- #
def _choose_image(data_dir_ok: bool) -> tuple[np.ndarray | None, str, np.ndarray | None, str | None]:
    """Devuelve (imagen BGR, nombre, máscara real o None, tipo real o None)."""
    options = ["Subir una imagen"]
    if data_dir_ok:
        options.insert(0, "Elegir una imagen de ejemplo (MVTec AD)")
    source = st.radio("Origen de la imagen", options, horizontal=True)

    if source.startswith("Subir"):
        uploaded = st.file_uploader("Foto de la pieza (PNG o JPG)", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is None:
            return None, "", None, None
        image = _decode_upload(uploaded)
        if image is None:
            st.error("No se pudo leer el archivo como imagen.")
            return None, "", None, None
        return image, uploaded.name, None, None

    df = _test_index(str(DATA_DIR))
    c1, c2 = st.columns([1, 2])
    with c1:
        kinds = ["todas"] + sorted(df["defect_type"].unique())
        kind = st.selectbox("Tipo de pieza", kinds, help="`good` = pieza sana; el resto son defectos reales.")
    subset = df if kind == "todas" else df[df["defect_type"] == kind]
    labels = [f"{r.defect_type}/{r.filename}" for r in subset.itertuples()]
    with c2:
        choice = st.selectbox("Imagen", labels)
    row = subset.iloc[labels.index(choice)]
    image = load_image_bgr(row["filepath"])
    mask = None
    if isinstance(row["ground_truth_path"], str) and row["ground_truth_path"]:
        mask = cv2.imread(row["ground_truth_path"], cv2.IMREAD_GRAYSCALE)
    return image, choice, mask, row["defect_type"]


def _render_result(
    model: PCAAnomalyDetector,
    image: np.ndarray,
    name: str,
    k: int,
    threshold: float,
    real_mask: np.ndarray | None,
    real_type: str | None,
) -> None:
    res = analyze_image(model, image, k=k, threshold=threshold)

    if res.is_defective:
        st.error(f"### ❌ PIEZA {res.verdict}\nEl error de reconstrucción supera el umbral.")
    else:
        st.success(f"### ✅ PIEZA {res.verdict}\nEl error de reconstrucción está dentro de lo normal.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MSE de reconstrucción", f"{res.mse:.5f}")
    m2.metric("Umbral", f"{res.threshold:.5f}")
    m3.metric("MSE / umbral", f"{res.anomaly_score:.2f}", help="Mayor a 1 = defectuosa")
    if real_type is not None:
        truth = "sana" if real_type == "good" else f"defectuosa ({real_type})"
        correct = res.is_defective == (real_type != "good")
        m4.metric("Etiqueta real", truth, delta="acierta" if correct else "se equivoca",
                  delta_color="normal" if correct else "inverse")
    else:
        m4.metric("Componentes usados", f"{res.k}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _show(_bgr_to_rgb(image), "1. Original")
    with c2:
        _show(res.preprocessed, "2. Preprocesada (lo que ve el PCA)")
    with c3:
        _show(res.reconstructed, f"3. Reconstrucción con k = {res.k}")
    with c4:
        _show(res.heatmap.overlay_rgb, "4. Mapa de calor del error")

    st.caption(
        "El mapa de calor se normaliza dentro de cada imagen: marca *dónde* es mayor el error, "
        "no *cuánto*. Para decidir si la pieza falla se usa el MSE contra el umbral."
    )

    if real_mask is not None:
        with st.expander("Comparar con la máscara real del defecto (ground truth)"):
            a, b = st.columns(2)
            with a:
                _show(res.heatmap.overlay_rgb, "Mapa de calor del modelo")
            with b:
                _show(cv2.resize(real_mask, (res.heatmap.overlay_rgb.shape[1],) * 2), "Defecto real")

    with st.expander("Comparar reconstrucciones con distintos k"):
        options = [v for v in (0, 1, 3, 5, 10, 20, 30, 50, 75, 100, 150) if v <= model.max_components]
        chosen = st.multiselect("Valores de k", options, default=[v for v in (5, 20, 50, 150) if v in options])
        if chosen:
            cols = st.columns(len(chosen))
            for col, kk in zip(cols, sorted(chosen)):
                alt = analyze_image(model, image, k=kk, threshold=model.get_threshold(kk))
                with col:
                    _show(alt.reconstructed, f"k = {kk} · MSE {alt.mse:.4f}")
        st.caption(
            "Con pocos componentes la reconstrucción es borrosa (solo la forma general). "
            "Con muchos, el PCA empieza a reconstruir también el defecto y el error baja."
        )


def _render_test_evaluation(model: PCAAnomalyDetector, k: int, threshold: float) -> None:
    """Métricas sobre todo el set de test con el k y el umbral elegidos (se actualizan en vivo)."""
    st.subheader("Desempeño con estos parámetros sobre el set de test")
    errors = _test_errors(str(DATA_DIR), str(FINAL_MODEL_PATH), k)
    _, df = _test_matrix(str(DATA_DIR), str(FINAL_MODEL_PATH))
    y_true = df["is_defective"].to_numpy()
    y_pred = errors > threshold
    met = classification_metrics(y_true, y_pred)

    c = st.columns(5)
    c[0].metric("Precisión", f"{met['precision']:.2f}")
    c[1].metric("Recall", f"{met['recall']:.2f}", help="Fracción de piezas defectuosas detectadas")
    c[2].metric("Especificidad", f"{met['specificity']:.2f}", help="Fracción de piezas sanas aprobadas")
    c[3].metric("F1-score", f"{met['f1']:.2f}")
    c[4].metric("Exactitud", f"{met['accuracy']:.2f}")

    left, right = st.columns(2)
    with left:
        cm = pd.DataFrame(
            [[met["tn"], met["fp"]], [met["fn"], met["tp"]]],
            index=["Real: sana", "Real: defectuosa"],
            columns=["Predicha: sana", "Predicha: defectuosa"],
        )
        st.markdown("**Matriz de confusión**")
        st.dataframe(cm)
    with right:
        per_type = (
            df.assign(detectada=y_pred)
            .groupby("defect_type")["detectada"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "marcadas defectuosas", "count": "imágenes"})
        )
        st.markdown("**Piezas marcadas como defectuosas, por tipo**")
        st.dataframe(per_type)

    st.caption(
        f"El set de test tiene {int((~y_true).sum())} piezas sanas y {int(y_true.sum())} defectuosas: "
        "está desbalanceado, así que la exactitud sola engaña; conviene mirar precisión y recall."
    )


# --------------------------------------------------------------------------- #
# Punto de entrada de la pestaña
# --------------------------------------------------------------------------- #
def render_demo_tab() -> None:
    st.header("Demo interactiva: ¿pasa o no pasa el control de calidad?")
    st.markdown(
        "Sube la foto de una tuerca (o elige una de ejemplo), ajusta el **número de componentes $k$** "
        "y el **umbral de error**, y observa cómo el PCA, entrenado solo con piezas sanas, "
        "reconstruye la pieza y marca dónde falla."
    )

    if not Path(FINAL_MODEL_PATH).exists():
        st.error(f"No se encontró el modelo entrenado en `{FINAL_MODEL_PATH}`.")
        return
    model = _load_model(str(FINAL_MODEL_PATH))

    data_ok = DATA_DIR.exists() and not _test_index(str(DATA_DIR)).empty
    if not data_ok:
        st.info(
            "No se encontró el dataset local, así que solo puedes **subir una imagen**. "
            "Para habilitar las imágenes de ejemplo ejecuta `python scripts/download_mvtec.py`."
        )

    # ---- Parámetros ------------------------------------------------------------
    st.subheader("Parámetros")
    p1, p2 = st.columns(2)
    with p1:
        default_k = model.default_k if model.default_k is not None else model.max_components
        k = st.slider(
            "Número de componentes principales (k)",
            0, model.max_components, int(default_k),
            help="k = 0 compara contra la pieza promedio, sin PCA. Valores altos reconstruyen más detalle.",
        )
    calibrated = float(model.get_threshold(k))
    with p2:
        use_cal = st.checkbox(
            "Usar el umbral calibrado para este k", value=True,
            help="Percentil 99 del error de las piezas sanas de validación.",
        )
        lo, hi = _threshold_bounds(model)
        if use_cal:
            threshold = calibrated
            st.caption(f"Umbral calibrado: **{threshold:.5f}** (MSE)")
        else:
            # la clave depende de k: al mover k el slider vuelve al valor calibrado de ese k
            milli = st.slider(
                "Umbral de error (MSE × 10⁻³)", lo, hi,
                float(np.clip(round(calibrated * 1000.0, 2), lo, hi)), step=0.05,
                key=f"thr_slider_{k}",
                help="Bajarlo detecta más defectos pero también rechaza más piezas sanas.",
            )
            threshold = milli / 1000.0

    st.divider()

    # ---- Imagen y resultado ---------------------------------------------------
    image, name, real_mask, real_type = _choose_image(data_ok)
    if image is None:
        st.info("Elige o sube una imagen para ver el análisis.")
    else:
        _render_result(model, image, name, k, threshold, real_mask, real_type)

    # ---- Métricas globales -------------------------------------------------------
    if data_ok:
        st.divider()
        _render_test_evaluation(model, k, threshold)