"""Aplicación principal Streamlit: Detección de Defectos Superficiales (Visión + PCA)."""

from __future__ import annotations

import streamlit as st

from src.ui.architecture_conclusions import (
    render_architecture_tab,
    render_conclusions_and_references_tab,
)
from src.ui.intro_methodology import render_introduction_tab, render_methodology_tab
from src.ui.interactive_demo import render_demo_tab
from src.ui.results_discussion import render_results_tab

st.set_page_config(
    page_title="Detección de Defectos Industriales - MVTec AD + PCA",
    page_icon="🔍",
    layout="wide",
)

st.title("Detección de Defectos Superficiales en Piezas Industriales")
st.caption(
    "Laboratorio 3 - Programación Científica (UCN) | Visión por Computador y PCA sobre MVTec AD"
)

tab_intro, tab_method, tab_demo, tab_results, tab_arch, tab_concl = st.tabs(
    [
        "📖 Introducción y Datos",
        "⚙️ Metodología y Pipeline",
        "🔬 Demo interactiva",
        "📊 Resultados y Discusión",
        "🏗️ Arquitectura (UML)",
        "✅ Conclusiones y Referencias",
    ]
)

with tab_intro:
    render_introduction_tab()

with tab_method:
    render_methodology_tab()

with tab_demo:
    render_demo_tab()

with tab_results:
    render_results_tab()

with tab_arch:
    render_architecture_tab()

with tab_concl:
    render_conclusions_and_references_tab()