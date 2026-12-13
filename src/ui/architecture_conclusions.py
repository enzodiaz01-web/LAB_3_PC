"""Pestañas de Arquitectura del software, Conclusiones y Referencias."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.results_analysis import load_results, pca_contribution

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
UML_IMG = ROOT_DIR / "assets" / "uml_diagram.png"
UML_SRC = ROOT_DIR / "docs" / "uml_diagram.mmd"


@st.cache_data(show_spinner=False)
def _final_numbers() -> dict | None:
    """Cifras de la configuración final, leídas de los CSV (así el texto nunca queda desfasado)."""
    bundle = load_results()
    if bundle.is_empty or "best" not in bundle.run_info:
        return None
    best = bundle.run_info["best"]
    config, k = best["config"], int(best["k"])
    exp = bundle.experiments
    row = exp[(exp["config"] == config) & (exp["k"] == k)].iloc[0]
    contrib = pca_contribution(exp, config, metric="auroc", k=k)
    contrib_px = pca_contribution(exp, config, metric="pixel_auroc", k=k)
    types = {
        t: float(row[f"recall_{t}"])
        for t in ("bent", "color", "flip", "scratch")
        if f"recall_{t}" in row.index
    }
    return {
        "config": config,
        "k": k,
        "auroc": float(row["auroc"]),
        "pixel_auroc": float(row["pixel_auroc"]),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
        "specificity": float(row["specificity"]),
        "f1": float(row["f1"]),
        "variance": float(row["explained_variance"]),
        "oracle_f1": float(row["oracle_f1"]) if "oracle_f1" in row.index else None,
        "auroc_k0": contrib["metric_without_pca"],
        "pixel_k0": contrib_px["metric_without_pca"],
        "recall_by_type": types,
        "n_configs": int(exp["config"].nunique()),
        "n_experiments": int(len(exp)),
        "partitions": bundle.run_info.get("partitions", {}),
    }


def _render_mermaid(source: str, height: int = 900) -> None:
    """Dibuja un diagrama Mermaid en el navegador (necesita internet para cargar mermaid.js)."""
    import html

    import streamlit.components.v1 as components

    page = f"""
    <div class="mermaid" style="background:white;padding:8px">{html.escape(source)}</div>
    <script type="module">
      import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11.4.0/dist/mermaid.esm.min.mjs";
      mermaid.initialize({{ startOnLoad: true, theme: "default" }});
    </script>
    """
    components.html(page, height=height, scrolling=True)


# --------------------------------------------------------------------------- #
# Arquitectura
# --------------------------------------------------------------------------- #
def render_architecture_tab() -> None:
    st.header("Arquitectura del software")
    st.markdown(
        "El proyecto separa **interfaz**, **lógica de aplicación** y **procesamiento de datos**. "
        "Las pestañas de Streamlit no contienen algoritmos: solo llaman a funciones de `src/`, "
        "que se pueden probar y reutilizar sin abrir la app."
    )

    st.subheader("Diagrama UML")
    if UML_IMG.exists():
        st.image(str(UML_IMG), caption="Diagrama UML de clases y módulos del proyecto")
    elif UML_SRC.exists():
        _render_mermaid(UML_SRC.read_text(encoding="utf-8"))
        st.caption("Diagrama UML de clases y módulos del proyecto (dibujado desde `docs/uml_diagram.mmd`).")
    else:
        st.warning("Faltan `assets/uml_diagram.png` y `docs/uml_diagram.mmd`.")
    if UML_SRC.exists():
        with st.expander("Ver el código fuente del diagrama (Mermaid)"):
            st.code(UML_SRC.read_text(encoding="utf-8"), language="text")

    st.subheader("Capas y responsabilidades")
    layers = pd.DataFrame(
        [
            ("Interfaz (Streamlit)", "`app.py`, `src/ui/*`",
             "Mostrar resultados y recibir parámetros del usuario (sliders, subida de imagen). Sin cálculo propio."),
            ("Lógica de aplicación", "`inference.py`, `results_analysis.py`, `experiments.py`, `metrics.py`",
             "Orquestar el flujo: cargar el modelo, analizar una imagen, calcular métricas y resumir los experimentos."),
            ("Procesamiento y modelo", "`preprocessing.py`, `heatmap.py`, `pca_model.py`",
             "Filtros, CLAHE, Sobel/LBP, vectorización, PCA con NumPy, reconstrucción, MSE y mapa de calor."),
            ("Datos y artefactos", "`data_loader.py`, `models/`, `results/`, `data/`",
             "Leer imágenes de MVTec AD, y guardar o cargar el modelo `.pkl` y los CSV de resultados."),
        ],
        columns=["Capa", "Módulos", "Responsabilidad"],
    )
    st.dataframe(layers, hide_index=True)

    st.subheader("Decisiones de diseño")
    st.markdown(
        """
        - **Una sola función de entrada para analizar una pieza**: `analyze_image(model, imagen, k, umbral)`
          devuelve un `AnalysisResult` con la imagen preprocesada, la reconstrucción, el mapa de calor,
          el MSE y el veredicto. La demo y la pestaña de resultados usan la misma función.
        - **El modelo guarda su propia configuración**: el `PCAAnomalyDetector` lleva dentro el
          `PreprocessConfig` con el que fue entrenado, así que una imagen nueva siempre se preprocesa igual
          que en el entrenamiento (evita un error silencioso muy común).
        - **Entrenar una vez, usar muchas**: los experimentos se corren aparte (`scripts/run_experiments.py`)
          y la app solo carga el `.pkl` y los CSV; mover un slider no reentrena nada.
        - **Dataclasses para los resultados** (`PreprocessConfig`, `HeatmapResult`, `AnalysisResult`):
          datos tipados y sin lógica de interfaz.
        - **Caché en la app**: el modelo y el preprocesamiento del set de test se calculan una sola vez
          (`st.cache_resource` / `st.cache_data`); al mover el umbral solo se recalcula una comparación.
        - **Pruebas unitarias** (`tests/`) del PCA, las métricas, los filtros y el mapa de calor.
        """
    )

    st.subheader("Flujo de una consulta en la demo")
    st.code(
        "usuario sube imagen / mueve k y umbral\n"
        "  └─ interactive_demo.render_demo_tab()\n"
        "       └─ inference.analyze_image(model, imagen, k, umbral)\n"
        "            ├─ preprocessing.preprocess_image()      # gris → resize → filtro → CLAHE → Sobel\n"
        "            ├─ PCAAnomalyDetector.reconstruct_image()  # proyecta a k componentes y reconstruye\n"
        "            ├─ PCAAnomalyDetector.reconstruction_errors()  # MSE\n"
        "            └─ heatmap.generate_defect_heatmap()     # (original − reconstruida)² → mapa de calor\n"
        "       └─ veredicto: MSE > umbral  →  DEFECTUOSA, si no  →  APROBADA",
        language="text",
    )


# --------------------------------------------------------------------------- #
# Conclusiones
# --------------------------------------------------------------------------- #
def render_conclusions_tab() -> None:
    st.header("Conclusiones")
    nums = _final_numbers()
    if nums is None:
        st.warning("No se encontraron los resultados de los experimentos en `results/`.")
        return

    part = nums["partitions"]
    st.markdown(
        f"""
        Se evaluaron **{nums['n_configs']} configuraciones** de preprocesamiento × **14 valores de k**
        ({nums['n_experiments']} experimentos) con {part.get('train', '?')} imágenes sanas de entrenamiento,
        {part.get('val', '?')} de validación (para fijar el umbral) y {part.get('test', '?')} de prueba.
        La configuración final es **`{nums['config']}`** con **k = {nums['k']}**
        ({nums['variance']:.0%} de la varianza explicada).
        """
    )

    c = st.columns(4)
    c[0].metric("AUROC de imagen", f"{nums['auroc']:.2f}", help="1.0 = separa perfecto; 0.5 = azar")
    c[1].metric("AUROC por píxel", f"{nums['pixel_auroc']:.2f}", help="Qué tan bien localiza el defecto")
    c[2].metric("Precisión", f"{nums['precision']:.2f}")
    c[3].metric("Recall", f"{nums['recall']:.2f}")

    st.subheader("Cumplimiento de los objetivos")
    st.markdown(
        f"""
        | Objetivo | ¿Se cumplió? | Evidencia |
        |---|---|---|
        | Detectar piezas falladas entrenando **solo con piezas sanas** | ✅ Sí, con límites | El PCA nunca vio un defecto. AUROC de imagen {nums['auroc']:.2f}. |
        | Comparar filtros y número de componentes $k$ | ✅ Sí | {nums['n_configs']} configuraciones × 14 valores de k, en la pestaña de Resultados. |
        | Mapas de calor que ubiquen el defecto | ✅ Sí | AUROC por píxel de {nums['pixel_auroc']:.2f} contra las máscaras reales. |
        | Aplicación Streamlit para probar el modelo y presentar el trabajo | ✅ Sí | Demo interactiva + pestañas informativas. |
        """
    )

    st.subheader("Principales conclusiones")
    st.markdown(
        f"""
        1. **El PCA sí aporta.** Con la misma configuración, sin PCA (k = 0, comparar con la pieza promedio)
           el AUROC de imagen es {nums['auroc_k0']:.2f} (equivalente al azar) y por píxel {nums['pixel_k0']:.2f};
           con k = {nums['k']} sube a {nums['auroc']:.2f} y {nums['pixel_auroc']:.2f}.
        2. **Localiza mejor de lo que clasifica.** El mapa de calor ubica bien la zona anómala
           (AUROC por píxel {nums['pixel_auroc']:.2f}), pero la decisión pieza completa buena/mala es mucho más débil
           (AUROC {nums['auroc']:.2f}).
        3. **El umbral manda.** Con el umbral conservador (percentil 99 de las sanas) casi no hay falsos
           positivos (especificidad {nums['specificity']:.2f}), pero se escapan muchos defectos
           (recall {nums['recall']:.2f}). {"Con el umbral que maximiza F1 en test (una cota optimista) el F1 sube de "
           f"{nums['f1']:.2f} a {nums['oracle_f1']:.2f}, a costa de rechazar muchas piezas sanas." if nums['oracle_f1'] else ""}
           El deslizador de la demo permite ver este compromiso.
        4. **Preprocesar importa.** Filtrar el ruido y usar Sobel mejoran la separación;
           agregar LBP no ayudó en promedio (ver pestaña de Resultados).
        """
    )

    st.subheader("Limitaciones")
    if nums["recall_by_type"]:
        rec = pd.DataFrame(
            {"Tipo de defecto": list(nums["recall_by_type"]), "Recall": list(nums["recall_by_type"].values())}
        )
        rec["Recall"] = rec["Recall"].map(lambda v: f"{v:.0%}")
        names = {"bent": "bent (lóbulo doblado)", "color": "color (mancha)", "flip": "flip (pieza dada vuelta)",
                 "scratch": "scratch (rayas)"}
        rec["Tipo de defecto"] = rec["Tipo de defecto"].map(lambda t: names.get(t, t))
        st.markdown("**Detección por tipo de defecto** con el umbral final:")
        st.dataframe(rec, hide_index=True)
    st.markdown(
        """
        - **Defectos sutiles**: las rayas y las manchas de color pequeñas casi no cambian la forma de la
          pieza, así que el error de reconstrucción global apenas sube y el modelo las deja pasar.
          Los defectos que cambian la pieza completa (`flip`) se detectan sin problema.
        - **Una sola categoría** (`metal_nut`) de las 15 de MVTec AD: no se probó que la misma receta funcione
          con otras piezas, texturas o iluminaciones.
        - **El PCA es lineal y global**: modela bien la apariencia media pero no los detalles locales.
        - **Poca data de test sana** (22 piezas sanas frente a 93 defectuosas): las métricas tienen
          bastante incertidumbre y la exactitud sola es engañosa.
        - **Selección sobre el set de test**: la configuración final se eligió mirando métricas de test,
          lo que es algo optimista; lo ideal sería un tercer conjunto reservado solo para evaluar.
        - **Sensible a la posición y la luz**: la pieza debe fotografiarse alineada y con iluminación parecida
          a la del entrenamiento.
        """
    )

    st.subheader("Posibles mejoras")
    st.markdown(
        """
        - Evaluar por **parches locales** (error máximo por zona) en vez del MSE de toda la imagen.
        - Probar **PCA por ventanas / probabilístico** o un **autoencoder**, y comparar con características
          de redes preentrenadas (p. ej. PaDiM, PatchCore).
        - **Calibrar el umbral por tipo de uso**: más estricto si lo importante es no dejar pasar defectos.
        - Aumentar de datos y **validar con un tercer conjunto** reservado; repetir en otras categorías de MVTec AD.
        - Alinear automáticamente la pieza (corrección de rotación) antes del PCA.
        """
    )


# --------------------------------------------------------------------------- #
# Referencias
# --------------------------------------------------------------------------- #
def render_references_section() -> None:
    st.header("Referencias")
    st.markdown(
        """
        **Datos**
        - Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World
          Dataset for Unsupervised Anomaly Detection*. IEEE/CVF Conference on Computer Vision and Pattern
          Recognition (CVPR), pp. 9592–9600. <https://www.mvtec.com/company/research/datasets/mvtec-ad>
        - Copia de la categoría `metal_nut` utilizada para la descarga:
          <https://huggingface.co/datasets/MSherbinii/mvtec-ad-metal-nut>

        **Método**
        - Turk, M., & Pentland, A. (1991). Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1), 71–86.
        - Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: a review and recent developments.
          *Philosophical Transactions of the Royal Society A*, 374(2065), 20150202.
        - Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. En *Graphics Gems IV*, pp. 474–485.
        - Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant
          texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.

        **Herramientas**
        - Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
        - McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*.
        - Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
        - van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.
        - Documentación de Streamlit: <https://docs.streamlit.io>

        **Enunciado**
        - Rabi, C. A. (2026). *Laboratorio 3 – Trabajo Final*. Programación Científica, Universidad Católica del Norte.
        """
    )


def render_conclusions_and_references_tab() -> None:
    render_conclusions_tab()
    st.divider()
    render_references_section()