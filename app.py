"""Aplicación principal Streamlit: Detección de Defectos Superficiales (Visión + PCA)."""

from __future__ import annotations

import streamlit as st

from src.ui.intro_methodology import render_introduction_tab, render_methodology_tab

st.set_page_config(
    page_title="Detección de Defectos Industriales - MVTec AD + PCA",
    page_icon="🔍",
    layout="wide",
)

st.title("Detección de Defectos Superficiales en Piezas Industriales")
st.caption(
    "Laboratorio 3 - Programación Científica (UCN) | Visión por Computador y PCA sobre MVTec AD"
)

tab_intro, tab_method = st.tabs(
    [
        "📖 Introducción y Datos",
        "⚙️ Metodología, Filtros y Pipeline",
    ]
)

with tab_intro:
    render_introduction_tab()

with tab_method:
    render_methodology_tab()
