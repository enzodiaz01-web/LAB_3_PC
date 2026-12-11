from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments import select_best
from src.metrics import classification_metrics, roc_auc, roc_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

METRIC_LABELS = {
    "combined_auroc": "AUROC combinado (imagen + píxel)",
    "auroc": "AUROC imagen",
    "pixel_auroc": "AUROC píxel",
    "f1": "F1",
    "balanced_accuracy": "Accuracy balanceada",
}

FACTOR_LABELS = {
    "noise_filter": "Filtro de ruido",
    "clahe": "CLAHE",
    "feature_mode": "Bordes / textura",
    "standardize": "Estandarización (z-score)",
}


@dataclass
class ResultsBundle:
    experiments: pd.DataFrame
    scores: pd.DataFrame
    variance: pd.DataFrame
    projections: pd.DataFrame
    thresholds: pd.DataFrame
    run_info: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return self.experiments.empty


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_results(results_dir: str | Path = RESULTS_DIR) -> ResultsBundle:
    results_dir = Path(results_dir)
    info_path = results_dir / "run_info.json"
    return ResultsBundle(
        experiments=_read_csv(results_dir / "experiments.csv"),
        scores=_read_csv(results_dir / "scores.csv"),
        variance=_read_csv(results_dir / "variance.csv"),
        projections=_read_csv(results_dir / "projections.csv"),
        thresholds=_read_csv(results_dir / "threshold_comparison.csv"),
        run_info=json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {},
    )


def config_label(row: pd.Series | dict) -> str:
    clahe = "CLAHE" if row["clahe"] else "sin CLAHE"
    scaling = "z-score" if row["standardize"] else "centrado"
    return f"{row['noise_filter']} · {clahe} · {row['feature_mode']} · {scaling}"


def best_row(experiments: pd.DataFrame, metric: str = "combined_auroc", k_tolerance: float = 0.005) -> pd.Series:
    return select_best(experiments, metric, k_tolerance)


def best_k_per_config(experiments: pd.DataFrame, metric: str = "auroc") -> pd.DataFrame:
    df = experiments[experiments["k"] > 0].sort_values([metric, "f1", "k"], ascending=[False, False, True])
    best = df.groupby("config", as_index=False).first()
    baseline = experiments[experiments["k"] == 0].set_index("config")[metric]
    best[f"{metric}_sin_pca"] = best["config"].map(baseline)
    best["ganancia_pca"] = best[metric] - best[f"{metric}_sin_pca"]
    best["etiqueta"] = best.apply(config_label, axis=1)
    return best.sort_values(metric, ascending=False).reset_index(drop=True)


def factor_effects(experiments: pd.DataFrame, k: int, metric: str = "auroc") -> pd.DataFrame:
    sub = experiments[experiments["k"] == k]
    frames = []
    for factor, label in FACTOR_LABELS.items():
        g = sub.groupby(factor)[metric].agg(["mean", "std", "max", "count"]).reset_index()
        g = g.rename(columns={factor: "nivel"})
        g["nivel"] = g["nivel"].astype(str)
        g.insert(0, "factor", label)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def filter_pivot(experiments: pd.DataFrame, k: int, standardize: bool, metric: str = "auroc") -> pd.DataFrame:
    sub = experiments[(experiments["k"] == k) & (experiments["standardize"] == standardize)].copy()
    sub["preprocesamiento"] = sub["noise_filter"] + np.where(sub["clahe"], " + CLAHE", "")
    return sub.pivot_table(index="preprocesamiento", columns="feature_mode", values=metric, aggfunc="mean")


def pca_contribution(experiments: pd.DataFrame, config: str, metric: str = "auroc", k: int | None = None) -> dict:
    sub = experiments[experiments["config"] == config].sort_values("k")
    base = sub[sub["k"] == 0].iloc[0]
    with_pca = sub[sub["k"] > 0]
    best = with_pca[with_pca["k"] == k].iloc[0] if k is not None else with_pca.sort_values([metric, "f1"], ascending=False).iloc[0]
    return {
        "k_best": int(best["k"]),
        "metric_without_pca": float(base[metric]),
        "metric_with_pca": float(best[metric]),
        "f1_without_pca": float(base["f1"]),
        "f1_with_pca": float(best["f1"]),
        "gain": float(best[metric] - base[metric]),
        "explained_variance": float(best["explained_variance"]),
    }


def test_scores(scores: pd.DataFrame, config: str, k: int) -> pd.DataFrame:
    return scores[(scores["config"] == config) & (scores["k"] == k)].reset_index(drop=True)


def evaluate_threshold(scores: pd.DataFrame, config: str, k: int, threshold: float) -> dict:
    sub = test_scores(scores, config, k)
    test = sub[sub["subset"] == "test"]
    y = test["is_defective"].to_numpy(dtype=bool)
    e = test["mse"].to_numpy()
    return {**classification_metrics(y, e > threshold), "auroc": roc_auc(y, e)}


def roc_for(scores: pd.DataFrame, config: str, k: int) -> pd.DataFrame:
    test = test_scores(scores, config, k).query("subset == 'test'")
    return roc_curve(test["is_defective"].to_numpy(dtype=bool), test["mse"].to_numpy())


def defect_type_summary(scores: pd.DataFrame, config: str, k: int, threshold: float) -> pd.DataFrame:
    test = test_scores(scores, config, k).query("subset == 'test'").copy()
    test["detectada"] = test["mse"] > threshold
    good = test[~test["is_defective"]]["mse"].to_numpy()
    rows = []
    for dtype, g in test.groupby("defect_type"):
        rows.append(
            {
                "tipo": dtype,
                "n": len(g),
                "marcadas_defectuosas": int(g["detectada"].sum()),
                "tasa": float(g["detectada"].mean()),
                "mse_media": float(g["mse"].mean()),
                "mse_mediana": float(g["mse"].median()),
                "auroc_vs_good": roc_auc(
                    np.r_[np.zeros(len(good)), np.ones(len(g))], np.r_[good, g["mse"].to_numpy()]
                )
                if dtype != "good"
                else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["metrica"] = np.where(out["tipo"] == "good", "falsos positivos", "recall (detección)")
    return out.sort_values("tipo", key=lambda s: s.ne("good")).reset_index(drop=True)


def select_cases(scores: pd.DataFrame, config: str, k: int, threshold: float, n: int = 3) -> dict[str, pd.DataFrame]:
    test = test_scores(scores, config, k).query("subset == 'test'").copy()
    test["pred"] = test["mse"] > threshold
    defects, goods = test[test["is_defective"]], test[~test["is_defective"]]
    return {
        "Defectos detectados con mayor error (verdaderos positivos)": defects[defects["pred"]].nlargest(n, "mse"),
        "Defectos no detectados (falsos negativos)": defects[~defects["pred"]].nsmallest(n, "mse"),
        "Piezas sanas rechazadas (falsos positivos)": goods[goods["pred"]].nlargest(n, "mse"),
        "Piezas sanas aprobadas (verdaderos negativos)": goods[~goods["pred"]].nsmallest(n, "mse"),
    }
