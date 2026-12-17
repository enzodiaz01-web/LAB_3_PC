from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_image_bgr
from src.inference import FINAL_MODEL_PATH, EXPERIMENT_MODELS_DIR, analyze_image
from src.pca_model import PCAAnomalyDetector
from src.results_analysis import (
    METRIC_LABELS,
    RESULTS_DIR,
    best_k_per_config,
    best_row,
    config_label,
    defect_type_summary,
    evaluate_threshold,
    factor_effects,
    filter_pivot,
    load_results,
    pca_contribution,
    roc_for,
    select_cases,
    test_scores,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "mvtec_ad" / "metal_nut"

COLORS = {"good": "#2a9d8f", "defect": "#e76f51", "val": "#8d99ae", "line": "#264653"}
DEFECT_COLORS = {
    "good": "#2a9d8f",
    "bent": "#e76f51",
    "color": "#f4a261",
    "flip": "#9b5de5",
    "scratch": "#e63946",
}


@st.cache_data(show_spinner=False)
def _load_bundle(results_dir: str):
    return load_results(results_dir)


@st.cache_resource(show_spinner=False)
def _load_model(path: str) -> PCAAnomalyDetector | None:
    p = Path(path)
    return PCAAnomalyDetector.load(p) if p.exists() else None


def _model_for(config: str) -> PCAAnomalyDetector | None:
    final = _load_model(str(FINAL_MODEL_PATH))
    if final is not None and final.metadata.get("config") == config:
        return final
    return _load_model(str(EXPERIMENT_MODELS_DIR / f"{config}.pkl"))


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _render_summary(bundle, best: pd.Series) -> None:
    info = bundle.run_info
    st.markdown(
        f"""
        Se evaluaron **{bundle.experiments['config'].nunique()} configuraciones de preprocesamiento**
        (filtro de ruido × CLAHE × bordes/textura × estandarización) combinadas con
        **{bundle.experiments['k'].nunique()} valores de $k$** (incluyendo $k=0$, que equivale a comparar contra
        la pieza promedio, es decir, *sin PCA*), lo que da **{len(bundle.experiments)} experimentos**.
        Cada experimento entrena el PCA solo con piezas sanas (`train`), calibra el umbral con piezas sanas
        reservadas (`val`) y mide el desempeño sobre `test` (sanas + defectuosas).
        """
    )
    if info:
        parts = info.get("partitions", {})
        st.caption(
            f"Ejecutado en `{info.get('hostname', '?')}` ({info.get('platform', '')}, {info.get('cpu_count', '?')} CPU) · "
            f"{info.get('finished_at', '')} · tiempo total {info.get('total_time_s', 0):.1f} s · "
            f"particiones train={parts.get('train')}, val={parts.get('val')}, test={parts.get('test')} · "
            f"umbral `{info.get('threshold_method')}` · semilla {info.get('seed')}"
        )

    st.markdown(f"##### Configuración final seleccionada: `{config_label(best)}` con $k = {int(best['k'])}$")
    c = st.columns(7)
    c[0].metric("AUROC imagen", f"{best['auroc']:.3f}")
    if "pixel_auroc" in best and pd.notna(best["pixel_auroc"]):
        c[1].metric("AUROC píxel (mapa de calor)", f"{best['pixel_auroc']:.3f}")
    c[2].metric("F1", f"{best['f1']:.3f}")
    c[3].metric("Precisión", f"{best['precision']:.3f}")
    c[4].metric("Recall", f"{best['recall']:.3f}")
    c[5].metric("Especificidad", f"{best['specificity']:.3f}")
    c[6].metric("Varianza explicada", _fmt_pct(best["explained_variance"]))


def _render_variance(bundle, config: str) -> None:
    st.subheader("3.1 Varianza explicada por los componentes principales")
    st.markdown(
        r"""
        Siguiendo los pasos de PCA vistos en Ciencia de Datos: (1) se centran los datos restando la media
        $\mu$ (y opcionalmente se estandarizan $Z = (x-\mu)/\sigma$), (2) se calcula la matriz de covarianza,
        (3) se obtienen sus valores y vectores propios ($A\mathbf{v} = \lambda \mathbf{v}$) y (4) se ordenan de mayor
        a menor. La proporción de varianza que explica el componente $i$ es $\lambda_i / \sum_j \lambda_j$.

        Como cada imagen tiene $D = 16.384$ píxeles, la covarianza $D \times D$ sería enorme (≈ 1 GB);
        por eso se usa la **matriz de Gram** $\frac{1}{N-1} Z Z^\top$ de tamaño $N \times N$, que tiene los mismos valores propios
        no nulos (truco de *Eigenfaces*, Turk & Pentland 1991).
        """
    )
    var = bundle.variance[bundle.variance["config"] == config]
    if var.empty:
        st.info("No hay datos de varianza para esta configuración.")
        return

    cum = var["cumulative_variance_ratio"].to_numpy()
    k90 = int(np.searchsorted(cum, 0.90) + 1) if cum[-1] >= 0.90 else None
    k95 = int(np.searchsorted(cum, 0.95) + 1) if cum[-1] >= 0.95 else None

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=var["component"], y=var["cumulative_variance_ratio"], mode="lines", name="Acumulada", line=dict(color=COLORS["line"], width=3)))
        for target, k_t, color, pos in ((0.90, k90, "#f4a261", "bottom right"), (0.95, k95, "#e76f51", "top right")):
            fig.add_hline(y=target, line_dash="dot", line_color=color, annotation_text=f"{int(target * 100)}% → k={k_t if k_t else f'>{len(cum)}'}", annotation_position=pos)
        fig.update_layout(title="Varianza explicada acumulada", xaxis_title="Número de componentes k", yaxis_title="Proporción", yaxis_tickformat=".0%", height=380, margin=dict(t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        top = var.head(30)
        fig = px.bar(top, x="component", y="explained_variance_ratio", title="Gráfico de sedimentación (primeros 30 componentes)", labels={"component": "Componente", "explained_variance_ratio": "Varianza explicada"})
        fig.update_traces(marker_color=COLORS["defect"])
        fig.update_layout(yaxis_tickformat=".1%", height=380, margin=dict(t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)

    def _need(k_t: int | None) -> str:
        return f"**{k_t} componentes**" if k_t else f"**más de {len(cum)} componentes**"

    st.markdown(
        f"Con esta configuración, **PC1 explica {_fmt_pct(var['explained_variance_ratio'].iloc[0])}** de la varianza "
        f"de las piezas sanas; se necesitan {_need(k90)} para el 90 % y {_need(k95)} para el 95 %, "
        f"frente a las 16.384 dimensiones originales (con {len(cum)} componentes se alcanza {_fmt_pct(cum[-1])})."
    )


def _render_eigenimages(config: str) -> None:
    st.subheader("3.2 Componentes principales como imágenes (\"eigen-tuercas\")")
    model = _model_for(config)
    if model is None:
        st.info("Modelo .pkl no disponible localmente. Ejecute `python scripts/run_experiments.py`.")
        return
    n = min(7, model.max_components)
    cols = st.columns(n + 1)
    cols[0].image(model.mean_image(), caption="Media μ (pieza promedio)", use_container_width=True)
    ratios = model.explained_variance_ratio_
    for i in range(n):
        cols[i + 1].image(model.eigenimage(i), caption=f"PC{i + 1} ({_fmt_pct(ratios[i])})", use_container_width=True)
    st.caption(
        "Cada componente es un vector propio reacomodado como imagen de 128×128 y una pieza nueva se reconstruye como "
        "la media más una combinación lineal de ellos. La media es un anillo borroso porque las tuercas aparecen en "
        "cualquier ángulo, y los primeros componentes tienen forma de aspas desfasadas: el PCA dedica sus direcciones de "
        "mayor varianza a representar la **rotación** de la pieza, no sus defectos. Esto explica por qué hacen falta "
        "decenas de componentes y por qué $k=0$ (plantilla fija) rinde tan mal."
    )


def _render_k_analysis(bundle, best: pd.Series, metric: str) -> None:
    st.subheader("3.3 Efecto del número de componentes $k$ y aporte del PCA")
    exp = bundle.experiments
    ranking = best_k_per_config(exp, metric)
    options = ranking["config"].tolist()
    default = options[:4]
    chosen = st.multiselect(
        "Configuraciones a comparar",
        options,
        default=default,
        format_func=lambda c: config_label(exp[exp["config"] == c].iloc[0]),
    )
    sub = exp[exp["config"].isin(chosen)].copy()
    sub["configuración"] = sub.apply(config_label, axis=1)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(sub, x="k", y=metric, color="configuración", markers=True, title=f"{METRIC_LABELS[metric]} en test según k", labels={metric: METRIC_LABELS[metric]})
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray", annotation_text="azar")
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.3), margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        cfg = best["config"]
        one = exp[exp["config"] == cfg].sort_values("k")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=one["k"], y=one["mse_train_mean"], name="Train (sanas)", mode="lines+markers", line=dict(color=COLORS["val"], dash="dot")))
        fig.add_trace(go.Scatter(x=one["k"], y=one["mse_val_mean"], name="Validación (sanas)", mode="lines+markers", line=dict(color=COLORS["line"])))
        fig.add_trace(go.Scatter(x=one["k"], y=one["mse_test_good_mean"], name="Test sanas", mode="lines+markers", line=dict(color=COLORS["good"])))
        fig.add_trace(go.Scatter(x=one["k"], y=one["mse_test_defect_mean"], name="Test defectuosas", mode="lines+markers", line=dict(color=COLORS["defect"])))
        fig.update_layout(title="Método del codo: MSE medio de reconstrucción vs k", xaxis_title="k", yaxis_title="MSE", height=420, legend=dict(orientation="h", y=-0.3), margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)

    contrib = pca_contribution(exp, best["config"], metric, int(best["k"]))
    st.markdown(
        f"""
        **¿Aporta el PCA?** Con $k=0$ la reconstrucción es simplemente la pieza promedio (equivale a comparar
        contra una plantilla, *sin PCA*): {METRIC_LABELS[metric]} = **{contrib['metric_without_pca']:.3f}**, F1 = {contrib['f1_without_pca']:.3f}.
        Con PCA y $k={contrib['k_best']}$ ({_fmt_pct(contrib['explained_variance'])} de varianza explicada) se llega a
        **{contrib['metric_with_pca']:.3f}** (F1 = {contrib['f1_with_pca']:.3f}), una diferencia de **{contrib['gain']:+.3f}**.

        En el gráfico del codo se ve el compromiso clave: al aumentar $k$ el error de entrenamiento cae a casi cero
        (el modelo memoriza las piezas sanas), pero también empieza a reconstruir bien los defectos, por lo que la
        **separación entre sanas y defectuosas** deja de crecer. El mejor $k$ no es el que minimiza el error, sino el
        que **maximiza la diferencia** entre ambos grupos.
        """
    )
    with st.expander("Mejor k por configuración (tabla Pandas)"):
        cols = ["etiqueta", "k", "explained_variance", metric, f"{metric}_sin_pca", "ganancia_pca", "f1", "precision", "recall"]
        if "pixel_auroc" in ranking:
            cols.append("pixel_auroc")
        st.dataframe(
            ranking[cols].style.format({c: "{:.3f}" for c in cols if c not in ("etiqueta", "k")}).background_gradient(subset=[metric], cmap="RdYlGn"),
            use_container_width=True,
            hide_index=True,
        )


def _render_filters(bundle, best: pd.Series, metric: str) -> None:
    st.subheader("3.4 Comparación de filtros de preprocesamiento")
    exp = bundle.experiments
    ks = sorted(k for k in exp["k"].unique() if k > 0)
    c1, c2 = st.columns([3, 1])
    with c1:
        k_sel = st.select_slider("k para comparar filtros", options=ks, value=int(best["k"]), key="filters_k")
    with c2:
        std_sel = st.radio("Escalado", [False, True], format_func=lambda s: "z-score" if s else "solo centrado", index=int(bool(best["standardize"])), horizontal=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        pivot = filter_pivot(exp, k_sel, std_sel, metric)
        fig = px.imshow(pivot, text_auto=".3f", color_continuous_scale="RdYlGn", aspect="auto", title=f"{METRIC_LABELS[metric]} por combinación de filtros (k={k_sel})", labels=dict(x="Bordes / textura", y="Ruido + contraste", color="valor"))
        fig.update_layout(height=420, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        effects = factor_effects(exp, k_sel, metric)
        fig = px.bar(effects, x="mean", y="nivel", color="factor", facet_row="factor", orientation="h", error_x="std", title=f"Efecto promedio de cada factor (k={k_sel})", labels={"mean": "promedio", "nivel": ""})
        fig.update_yaxes(matches=None)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(height=420, showlegend=False, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "El gráfico de la derecha promedia el desempeño agrupando por cada factor (Pandas `groupby`), "
        "lo que permite aislar el efecto de cada decisión de preprocesamiento manteniendo las demás variando."
    )


def _render_final_model(bundle, best: pd.Series, metric: str) -> None:
    st.subheader("3.5 Desempeño de la configuración final y elección del umbral")
    exp, scores = bundle.experiments, bundle.scores
    config = best["config"]
    ks = sorted(k for k in exp[exp["config"] == config]["k"].unique())
    c1, c2 = st.columns(2)
    with c1:
        k_sel = st.select_slider("Número de componentes k", options=ks, value=int(best["k"]), key="final_k")
    row = exp[(exp["config"] == config) & (exp["k"] == k_sel)].iloc[0]
    sub = test_scores(scores, config, k_sel)
    lo = float(np.floor(sub["mse"].min() * 1e5) / 1e5)
    hi = float(np.ceil(max(sub["mse"].quantile(0.995), row["threshold"] * 1.05) * 1e5) / 1e5)
    with c2:
        tau = st.slider("Umbral τ de MSE", min_value=lo, max_value=hi, value=round(float(row["threshold"]), 5), step=0.00001, format="%.5f", key=f"final_tau_{k_sel}")
    st.session_state["final_tau"] = tau

    m = evaluate_threshold(scores, config, k_sel, tau)
    cols = st.columns(6)
    cols[0].metric("Accuracy", f"{m['accuracy']:.3f}")
    cols[1].metric("Precisión", f"{m['precision']:.3f}")
    cols[2].metric("Recall", f"{m['recall']:.3f}")
    cols[3].metric("Especificidad", f"{m['specificity']:.3f}")
    cols[4].metric("F1", f"{m['f1']:.3f}")
    cols[5].metric("AUROC", f"{m['auroc']:.3f}")

    col1, col2, col3 = st.columns([3, 2, 2])
    with col1:
        plot_df = sub.copy()
        plot_df["grupo"] = np.where(plot_df["subset"] == "val", "val (sanas)", np.where(plot_df["is_defective"], "test defectuosas", "test sanas"))
        fig = px.histogram(plot_df, x="mse", color="grupo", nbins=40, barmode="overlay", opacity=0.65, color_discrete_map={"val (sanas)": COLORS["val"], "test sanas": COLORS["good"], "test defectuosas": COLORS["defect"]}, title="Distribución del error de reconstrucción")
        fig.add_vline(x=tau, line_dash="dash", line_color="black", annotation_text="τ")
        fig.update_layout(height=380, legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Pred. sana", "Pred. defectuosa"], y=["Real sana", "Real defectuosa"], title="Matriz de confusión")
        fig.update_layout(height=380, coloraxis_showscale=False, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    with col3:
        roc = roc_for(scores, config, k_sel)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=COLORS["defect"], width=3), name="ROC", fill="tozeroy", fillcolor="rgba(231,111,81,0.15)"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="gray"), name="azar"))
        fpr_cur = m["fp"] / max(m["fp"] + m["tn"], 1)
        fig.add_trace(go.Scatter(x=[fpr_cur], y=[m["recall"]], mode="markers", marker=dict(size=12, color="black"), name="τ actual"))
        fig.update_layout(title=f"Curva ROC (AUC={m['auroc']:.3f})", xaxis_title="Tasa falsos positivos", yaxis_title="Recall", height=380, showlegend=False, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)

    if not bundle.thresholds.empty:
        st.markdown("**Comparación de estrategias de umbral** (calibradas solo con piezas sanas de validación, salvo *oracle_f1*, que usa las etiquetas de test y sirve solo como cota superior):")
        th = bundle.thresholds[["method", "threshold", "accuracy", "precision", "recall", "specificity", "f1"]]
        st.dataframe(th.style.format({c: "{:.4f}" if c == "threshold" else "{:.3f}" for c in th.columns if c != "method"}).highlight_max(subset=["f1"], props="background-color: #1b7f4b; color: #ffffff; font-weight: bold"), use_container_width=True, hide_index=True)


def _render_defect_types(bundle, best: pd.Series) -> None:
    st.subheader("3.6 Análisis por tipo de defecto")
    config, k = best["config"], int(best["k"])
    tau = float(st.session_state.get("final_tau", best["threshold"]))
    k_state = int(st.session_state.get("final_k", k))
    summary = defect_type_summary(bundle.scores, config, k_state, tau)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(summary, x="tipo", y="tasa", color="tipo", color_discrete_map=DEFECT_COLORS, text=summary["tasa"].map(_fmt_pct), title="Proporción marcada como defectuosa", hover_data=["n", "marcadas_defectuosas", "auroc_vs_good"])
        fig.update_layout(yaxis_tickformat=".0%", showlegend=False, height=380, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        test = test_scores(bundle.scores, config, k_state).query("subset == 'test'")
        fig = px.box(test, x="defect_type", y="mse", color="defect_type", color_discrete_map=DEFECT_COLORS, points="all", title="Error de reconstrucción por tipo")
        fig.add_hline(y=tau, line_dash="dash", line_color="black", annotation_text="τ")
        fig.update_layout(showlegend=False, height=380, margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(summary.drop(columns=["metrica"]).style.format({"tasa": "{:.1%}", "mse_media": "{:.5f}", "mse_mediana": "{:.5f}", "auroc_vs_good": "{:.3f}"}), use_container_width=True, hide_index=True)
    st.caption("Para `good` la tasa corresponde a falsos positivos; para los defectos corresponde al recall de ese tipo.")


def _render_projection(bundle, config: str) -> None:
    st.subheader("3.7 Representación en el espacio de los dos primeros componentes")
    proj = bundle.projections[bundle.projections["config"] == config].copy()
    if proj.empty:
        return
    proj["grupo"] = np.where(proj["subset"] == "test", "test · " + proj["defect_type"], proj["subset"] + " · good")
    fig = px.scatter(proj, x="pc1", y="pc2", color="grupo", symbol="subset", hover_data=["relpath"], opacity=0.8, title="Proyección PC1 vs PC2 (reducción de 16.384 a 2 dimensiones)")
    fig.update_layout(height=480, margin=dict(t=50))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Las piezas sanas forman la nube de referencia que aprendió el PCA. Los defectos que caen dentro de la "
        "nube no se distinguen con solo 2 componentes: la detección se apoya en el error residual fuera del subespacio de k componentes."
    )


def _render_cases(bundle, best: pd.Series) -> None:
    st.subheader("3.8 Casos exitosos y casos difíciles")
    config = best["config"]
    k = int(st.session_state.get("final_k", best["k"]))
    tau = float(st.session_state.get("final_tau", best["threshold"]))
    model = _model_for(config)
    if model is None or not DATA_DIR.exists():
        st.info("Se requieren las imágenes de `data/` y el modelo `.pkl` para mostrar los casos.")
        return
    cases = select_cases(bundle.scores, config, k, tau, n=3)
    for title, df_case in cases.items():
        if df_case.empty:
            continue
        st.markdown(f"**{title}**")
        cols = st.columns(len(df_case))
        for col, (_, r) in zip(cols, df_case.iterrows()):
            path = DATA_DIR / r["relpath"]
            if not path.exists():
                continue
            res = analyze_image(model, load_image_bgr(path), k=k, threshold=tau)
            strip = np.hstack([
                cv2.cvtColor(res.preprocessed, cv2.COLOR_GRAY2RGB),
                cv2.cvtColor(res.reconstructed, cv2.COLOR_GRAY2RGB),
                res.heatmap.overlay_rgb,
            ])
            col.image(strip, caption=f"{r['defect_type']} · {Path(r['relpath']).name} · MSE={res.mse:.5f}", use_container_width=True)
    st.caption("Cada tira muestra: entrada preprocesada · reconstrucción PCA · mapa de calor del error superpuesto.")


def _render_local_score(bundle) -> None:
    exp = bundle.experiments
    if "auroc_local_max" not in exp:
        return
    st.subheader("3.9 MSE global vs. error máximo local")
    st.markdown(
        r"""
        El veredicto usa el **MSE global** de la imagen, que promedia los 16.384 píxeles. Como contraste se evaluó un
        puntaje alternativo: el **máximo del mapa de error suavizado** (Gaussiano, $\sigma=4$), que se fija en la zona
        más anómala en vez del promedio. Ambos puntajes salen del mismo modelo PCA, solo cambia cómo se resume el error.
        """
    )
    best_cfg = exp[exp["k"] > 0].groupby("config").agg(
        auroc_mse=("auroc", "max"), auroc_local=("auroc_local_max", "max")
    ).reset_index()
    best_cfg["etiqueta"] = best_cfg["config"].map(
        lambda c: config_label(exp[exp["config"] == c].iloc[0])
    )
    long = best_cfg.melt(id_vars=["config", "etiqueta"], value_vars=["auroc_mse", "auroc_local"], var_name="puntaje", value_name="AUROC")
    long["puntaje"] = long["puntaje"].map({"auroc_mse": "MSE global", "auroc_local": "Máximo local"})
    order = best_cfg.sort_values("auroc_local", ascending=False)["etiqueta"].tolist()
    fig = px.bar(long, x="AUROC", y="etiqueta", color="puntaje", barmode="group", orientation="h", category_orders={"etiqueta": order}, color_discrete_map={"MSE global": COLORS["line"], "Máximo local": COLORS["defect"]}, title="Mejor AUROC por configuración según el puntaje de anomalía")
    fig.add_vline(x=0.5, line_dash="dot", line_color="gray")
    fig.update_layout(height=max(420, 22 * len(order)), yaxis_title="", legend=dict(orientation="h", y=1.02, x=0), margin=dict(t=70))
    st.plotly_chart(fig, use_container_width=True)
    top = best_cfg.sort_values("auroc_local", ascending=False).iloc[0]
    wins = int((best_cfg["auroc_local"] > best_cfg["auroc_mse"]).sum())
    st.markdown(
        f"El máximo local supera al MSE global en **{wins} de {len(best_cfg)}** configuraciones; su mejor resultado es "
        f"**{top['auroc_local']:.3f}** con `{top['etiqueta']}` (frente a {exp['auroc'].max():.3f} del mejor MSE global). "
        "Esto confirma que los defectos son **locales** y que el promedio los diluye; es la extensión más directa del trabajo."
    )


def _render_discussion(bundle, best: pd.Series, metric: str) -> None:
    st.subheader("3.10 Discusión, configuración final y limitaciones")
    exp = bundle.experiments
    contrib = pca_contribution(exp, best["config"], metric, int(best["k"]))
    summary = defect_type_summary(bundle.scores, best["config"], int(best["k"]), float(best["threshold"]))
    defects = summary[summary["tipo"] != "good"].sort_values("auroc_vs_good")
    hardest, easiest = defects.iloc[0], defects.iloc[-1]
    k_level = exp[exp["k"] == int(best["k"])]
    by_feature = k_level.groupby("feature_mode")[metric].mean().sort_values(ascending=False)
    by_noise = k_level.groupby("noise_filter")[metric].mean().sort_values(ascending=False)
    by_clahe = k_level.groupby("clahe")[metric].mean()
    by_std = k_level.groupby("standardize")[metric].mean()

    tol = bundle.run_info.get("k_tolerance", 0.005)
    same_cfg = exp[(exp["config"] == best["config"]) & (exp["k"] > 0)]
    peak = same_cfg.sort_values(metric, ascending=False).iloc[0]
    k_txt = (
        f"El máximo de esta configuración se alcanza con $k={int(peak['k'])}$ ({peak[metric]:.3f}), pero desde "
        f"$k={int(best['k'])}$ la curva ya está a menos de {tol} de ese valor, así que se prefiere el **menor $k$** "
        f"(principio de parsimonia, igual que el método del codo): menos componentes, menos riesgo de reconstruir los "
        f"defectos y un modelo más liviano."
        if int(peak["k"]) != int(best["k"])
        else f"El máximo de esta configuración se alcanza justamente con $k={int(best['k'])}$."
    )
    metric_txt = (
        "el promedio entre el AUROC de imagen (¿la pieza está mala?) y el AUROC por píxel (¿el mapa de calor marca la zona "
        "correcta según las máscaras `ground_truth`?), porque los objetivos del proyecto son **detectar y localizar** la falla"
        if metric == "combined_auroc"
        else METRIC_LABELS[metric]
    )
    st.markdown(
        f"""
        **Justificación de la configuración final.** Se eligió `{config_label(best)}` con $k={int(best['k'])}$
        ({_fmt_pct(best['explained_variance'])} de varianza explicada). El criterio fue {metric_txt}. Se usan métricas AUROC
        porque miden la capacidad de separar sanas de defectuosas **sin depender de un umbral**. {k_txt}
        El umbral se fija después, usando solo piezas sanas de validación (percentil 99 del MSE), tal como ocurriría en
        una línea de producción real donde no se conocen los defectos de antemano.

        **Efecto de cada decisión (promedios con k={int(best['k'])}):**
        - Bordes/textura: el mejor en promedio fue `{by_feature.index[0]}` ({by_feature.iloc[0]:.3f}) y el peor `{by_feature.index[-1]}` ({by_feature.iloc[-1]:.3f}).
        - Filtro de ruido: `{by_noise.index[0]}` ({by_noise.iloc[0]:.3f}) vs `{by_noise.index[-1]}` ({by_noise.iloc[-1]:.3f}).
        - CLAHE: con {by_clahe.get(True, np.nan):.3f} vs sin {by_clahe.get(False, np.nan):.3f}.
        - Estandarización z-score: con {by_std.get(True, np.nan):.3f} vs solo centrado {by_std.get(False, np.nan):.3f}.

        **Aporte del PCA.** Frente a comparar con la pieza promedio ($k=0$), el PCA cambia el {METRIC_LABELS[metric]} de
        {contrib['metric_without_pca']:.3f} a {contrib['metric_with_pca']:.3f} ({contrib['gain']:+.3f}). El PCA permite que la
        "pieza esperada" se adapte a cada muestra (por ejemplo, a su orientación o brillo) en lugar de ser una plantilla fija.

        **Tipos de defecto.** El más fácil de detectar fue `{easiest['tipo']}` (AUROC {easiest['auroc_vs_good']:.3f}) y el más
        difícil `{hardest['tipo']}` (AUROC {hardest['auroc_vs_good']:.3f}).

        **Limitaciones de la metodología:**
        - Al trabajar en **escala de grises**, los defectos de tipo `color` pierden su principal señal.
        - El PCA es **lineal y global**: el MSE promedia 16.384 píxeles, por lo que defectos pequeños (rayas finas) aportan poco al error total.
        - Las tuercas aparecen con **distintas rotaciones**: las eigen-tuercas muestran que PC1 y PC2 modelan la orientación en vez de la superficie. Alinear las piezas antes del PCA (por ejemplo, estimando el ángulo con momentos de imagen) probablemente mejoraría el resultado.
        - La decisión por **MSE global** diluye defectos pequeños; la sección 3.9 muestra que un puntaje localizado mejora la detección con el mismo modelo.
        - El umbral se calibra con pocas piezas sanas de validación ({bundle.run_info.get('partitions', {}).get('val', '?')}), por lo que el percentil 99 es sensible a valores atípicos.
        - Con $k$ grande el modelo también aprende a reconstruir defectos: existe un compromiso entre fidelidad y capacidad de detección.
        """
    )


def render_results_tab() -> None:
    st.header("3. Resultados y Discusión")
    bundle = _load_bundle(str(RESULTS_DIR))
    if bundle.is_empty:
        st.warning(
            "Aún no hay resultados en `results/`. Ejecute los experimentos con "
            "`python scripts/run_experiments.py` (o `bash scripts/run_experiments_ucn.sh` en el servidor UCN)."
        )
        return

    metrics = [m for m in METRIC_LABELS if m in bundle.experiments]
    selection_metric = bundle.run_info.get("selection_metric", metrics[0])
    metric = st.radio(
        "Métrica para comparar y elegir la configuración",
        metrics,
        index=metrics.index(selection_metric) if selection_metric in metrics else 0,
        horizontal=True,
        format_func=METRIC_LABELS.get,
    )
    selected = bundle.run_info.get("best", {})
    if metric == selection_metric and selected:
        best = bundle.experiments[(bundle.experiments["config"] == selected["config"]) & (bundle.experiments["k"] == selected["k"])].iloc[0]
    else:
        best = best_row(bundle.experiments, metric, bundle.run_info.get("k_tolerance", 0.005))

    _render_summary(bundle, best)
    st.divider()
    config_options = best_k_per_config(bundle.experiments, metric)["config"].tolist()
    var_config = st.selectbox(
        "Configuración para analizar el PCA",
        config_options,
        index=config_options.index(best["config"]),
        format_func=lambda c: config_label(bundle.experiments[bundle.experiments["config"] == c].iloc[0]),
    )
    _render_variance(bundle, var_config)
    _render_eigenimages(var_config)
    st.divider()
    _render_k_analysis(bundle, best, metric)
    st.divider()
    _render_filters(bundle, best, metric)
    st.divider()
    _render_final_model(bundle, best, metric)
    st.divider()
    _render_defect_types(bundle, best)
    st.divider()
    _render_projection(bundle, var_config)
    st.divider()
    _render_cases(bundle, best)
    st.divider()
    _render_local_score(bundle)
    st.divider()
    _render_discussion(bundle, best, metric)

    with st.expander("Tabla completa de experimentos (experiments.csv)"):
        st.dataframe(bundle.experiments, use_container_width=True, hide_index=True)
        st.download_button(
            "Descargar CSV",
            bundle.experiments.to_csv(index=False).encode("utf-8"),
            file_name="experiments.csv",
            mime="text/csv",
        )
