from __future__ import annotations

import itertools
import json
import os
import platform
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from src.data_loader import load_image_bgr
from src.metrics import best_threshold, classification_metrics, pixel_auroc, roc_auc
from src.pca_model import THRESHOLD_METHODS, PCAAnomalyDetector, compute_threshold
from src.preprocessing import PreprocessConfig, images_to_matrix, resize_image, to_grayscale

DEFAULT_K_VALUES = (0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150)
DEFAULT_NOISE_FILTERS = ("none", "gaussian", "median")
DEFAULT_CLAHE = (False, True)
DEFAULT_FEATURES = ("none", "sobel", "lbp", "sobel+lbp")
DEFAULT_STANDARDIZE = (False, True)
LOCAL_SCORE_SIGMA = 4.0


@dataclass(frozen=True)
class ExperimentConfig:
    preprocess: PreprocessConfig
    standardize: bool = False

    @property
    def name(self) -> str:
        p = self.preprocess
        clahe = "clahe" if p.use_clahe else "noclahe"
        feature = p.feature_mode.replace("+", "-")
        scaling = "zscore" if self.standardize else "center"
        return f"{p.noise_filter}_{clahe}_{feature}_{scaling}"

    def describe(self) -> dict:
        p = self.preprocess
        return {
            "config": self.name,
            "noise_filter": p.noise_filter,
            "clahe": p.use_clahe,
            "feature_mode": p.feature_mode,
            "standardize": self.standardize,
            "image_size": f"{p.target_size[0]}x{p.target_size[1]}",
        }


def build_config_grid(
    noise_filters=DEFAULT_NOISE_FILTERS,
    clahe_options=DEFAULT_CLAHE,
    feature_modes=DEFAULT_FEATURES,
    standardize_options=DEFAULT_STANDARDIZE,
    base: PreprocessConfig | None = None,
) -> list[ExperimentConfig]:
    base = base or PreprocessConfig()
    return [
        ExperimentConfig(
            preprocess=replace(base, noise_filter=nf, use_clahe=cl, feature_mode=fm),
            standardize=st,
        )
        for nf, cl, fm, st in itertools.product(
            noise_filters, clahe_options, feature_modes, standardize_options
        )
    ]


def assign_subsets(df_index: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42) -> pd.DataFrame:
    df = df_index.copy()
    df["subset"] = df["split"]
    train_good = df[(df["split"] == "train") & (~df["is_defective"])].index.to_numpy()
    rng = np.random.default_rng(seed)
    n_val = int(round(len(train_good) * val_fraction))
    val_idx = rng.choice(train_good, size=n_val, replace=False) if n_val > 0 else []
    df.loc[val_idx, "subset"] = "val"
    df = df[~((df["subset"] == "train") & df["is_defective"])]
    return df.reset_index(drop=True)


def relative_path(path: str, category_dir: Path) -> str:
    try:
        return Path(path).resolve().relative_to(category_dir.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def load_base_images(df: pd.DataFrame, target_size: tuple[int, int]) -> list[np.ndarray]:
    return [resize_image(to_grayscale(load_image_bgr(p)), target_size) for p in df["filepath"]]


def load_masks(df: pd.DataFrame, target_size: tuple[int, int]) -> list[np.ndarray]:
    w, h = target_size
    masks = []
    for gt in df["ground_truth_path"].fillna(""):
        if gt and Path(gt).exists():
            m = cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
            masks.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST))
        else:
            masks.append(np.zeros((h, w), dtype=np.uint8))
    return masks


def smoothed_error_maps(
    X: np.ndarray, X_hat: np.ndarray, image_shape: tuple[int, int], sigma: float = 1.5
) -> list[np.ndarray]:
    sq = ((X - X_hat) ** 2).reshape(-1, *image_shape).astype(np.float32)
    return [cv2.GaussianBlur(e, (0, 0), sigmaX=sigma) if sigma > 0 else e for e in sq]


def evaluate_config(
    config: ExperimentConfig,
    base_images: dict[str, list[np.ndarray]],
    subsets: dict[str, pd.DataFrame],
    test_masks: list[np.ndarray],
    k_values: list[int],
    threshold_method: str = "p99",
    compute_pixel_auroc: bool = True,
) -> tuple[PCAAnomalyDetector, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    X = {name: images_to_matrix(imgs, config.preprocess) for name, imgs in base_images.items()}
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    model = PCAAnomalyDetector(
        n_components=max(k_values),
        standardize=config.standardize,
        preprocess_config=config.preprocess,
        threshold_method=threshold_method,
    ).fit(X["train"])
    t_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    errors = {name: model.reconstruction_errors_by_k(mat, k_values) for name, mat in X.items()}
    t_eval = time.perf_counter() - t0

    df_test = subsets["test"]
    y_test = df_test["is_defective"].to_numpy(dtype=bool)
    defect_types = sorted(t for t in df_test["defect_type"].unique() if t != "good")
    desc = config.describe()

    result_rows, score_rows = [], []
    for k in k_values:
        k_eff = min(k, model.max_components)
        tau = model.fit_threshold(errors["val"][k], k)
        e_test = errors["test"][k]
        pred = e_test > tau
        metrics = classification_metrics(y_test, pred)
        tau_opt, f1_opt = best_threshold(y_test, e_test, "f1")
        good_mean = float(e_test[~y_test].mean())
        defect_mean = float(e_test[y_test].mean())

        row = {
            **desc,
            "k": k,
            "k_effective": k_eff,
            "explained_variance": float(model.cumulative_variance_ratio_[k_eff - 1]) if k_eff > 0 else 0.0,
            "threshold_method": threshold_method,
            "threshold": tau,
            "mse_train_mean": float(errors["train"][k].mean()),
            "mse_val_mean": float(errors["val"][k].mean()),
            "mse_val_std": float(errors["val"][k].std()),
            "mse_test_good_mean": good_mean,
            "mse_test_defect_mean": defect_mean,
            "separation_ratio": defect_mean / good_mean if good_mean > 0 else np.nan,
            "auroc": roc_auc(y_test, e_test),
            **{m: metrics[m] for m in ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "tp", "fp", "tn", "fn")},
            "oracle_threshold": tau_opt,
            "oracle_f1": f1_opt,
        }
        for dt in defect_types:
            mask_dt = (df_test["defect_type"] == dt).to_numpy()
            row[f"recall_{dt}"] = float(pred[mask_dt].mean()) if mask_dt.any() else np.nan
            row[f"auroc_{dt}"] = roc_auc(y_test[mask_dt | ~y_test], e_test[mask_dt | ~y_test])
        result_rows.append(row)

        for subset_name in ("val", "test"):
            df_sub = subsets[subset_name]
            score_rows.append(
                pd.DataFrame(
                    {
                        "config": config.name,
                        "k": k,
                        "subset": subset_name,
                        "relpath": df_sub["relpath"].to_numpy(),
                        "defect_type": df_sub["defect_type"].to_numpy(),
                        "is_defective": df_sub["is_defective"].to_numpy(dtype=bool),
                        "mse": errors[subset_name][k],
                    }
                )
            )

    results = pd.DataFrame(result_rows)

    if compute_pixel_auroc:
        t0 = time.perf_counter()
        scores_test = model.transform(X["test"], model.max_components)
        pix, local = [], []
        for k in k_values:
            kk = min(k, model.max_components)
            X_hat = np.clip(model.inverse_transform(scores_test, kk), 0.0, 1.0)
            maps = smoothed_error_maps(X["test"], X_hat, model.image_shape)
            pix.append(pixel_auroc(maps, test_masks))
            local_maps = smoothed_error_maps(X["test"], X_hat, model.image_shape, sigma=LOCAL_SCORE_SIGMA)
            local.append(roc_auc(y_test, [m.max() for m in local_maps]))
        results["pixel_auroc"] = pix
        results["auroc_local_max"] = local
        results["combined_auroc"] = (results["auroc"] + results["pixel_auroc"]) / 2.0
        t_eval += time.perf_counter() - t0

    results["time_preprocess_s"] = t_prep
    results["time_fit_s"] = t_fit
    results["time_eval_s"] = t_eval

    variance = pd.DataFrame(
        {
            "config": config.name,
            "component": np.arange(1, model.max_components + 1),
            "eigenvalue": model.eigenvalues_,
            "explained_variance_ratio": model.explained_variance_ratio_,
            "cumulative_variance_ratio": model.cumulative_variance_ratio_,
        }
    )

    proj_rows = []
    for subset_name in ("train", "val", "test"):
        df_sub = subsets[subset_name]
        z = model.transform(X[subset_name], 2)
        proj_rows.append(
            pd.DataFrame(
                {
                    "config": config.name,
                    "subset": subset_name,
                    "relpath": df_sub["relpath"].to_numpy(),
                    "defect_type": df_sub["defect_type"].to_numpy(),
                    "is_defective": df_sub["is_defective"].to_numpy(dtype=bool),
                    "pc1": z[:, 0],
                    "pc2": z[:, 1],
                }
            )
        )

    model.metadata.update(
        {
            **desc,
            "threshold_method": threshold_method,
            "k_values": list(k_values),
            "n_train": int(X["train"].shape[0]),
            "n_val": int(X["val"].shape[0]),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "hostname": platform.node(),
        }
    )
    return model, results, pd.concat(score_rows, ignore_index=True), variance, pd.concat(proj_rows, ignore_index=True)


def threshold_comparison(
    scores: pd.DataFrame, config_name: str, k: int
) -> pd.DataFrame:
    sub = scores[(scores["config"] == config_name) & (scores["k"] == k)]
    val = sub[sub["subset"] == "val"]["mse"].to_numpy()
    test = sub[sub["subset"] == "test"]
    y = test["is_defective"].to_numpy(dtype=bool)
    e = test["mse"].to_numpy()
    rows = []
    for method in THRESHOLD_METHODS:
        tau = compute_threshold(val, method)
        rows.append({"config": config_name, "k": k, "method": method, "threshold": tau, **classification_metrics(y, e > tau)})
    tau_opt, _ = best_threshold(y, e, "f1")
    rows.append({"config": config_name, "k": k, "method": "oracle_f1", "threshold": tau_opt, **classification_metrics(y, e > tau_opt)})
    return pd.DataFrame(rows)


def select_best(
    results: pd.DataFrame, metric: str = "combined_auroc", k_tolerance: float = 0.005, tie_breaker: str = "f1"
) -> pd.Series:
    candidates = results[(results["k"] > 0) & results[metric].notna()]
    if candidates.empty:
        candidates = results[results["k"] > 0]
        metric = "auroc"
    top = candidates.sort_values([metric, tie_breaker, "k"], ascending=[False, False, True]).iloc[0]
    same = candidates[candidates["config"] == top["config"]]
    near = same[same[metric] >= top[metric] - k_tolerance]
    return near.sort_values(["k", metric], ascending=[True, False]).iloc[0]


def run_experiments(
    df_index: pd.DataFrame,
    category_dir: Path,
    configs: list[ExperimentConfig],
    k_values: list[int],
    results_dir: Path,
    models_dir: Path,
    threshold_method: str = "p99",
    val_fraction: float = 0.2,
    seed: int = 42,
    compute_pixel_auroc: bool = True,
    selection_metric: str = "combined_auroc",
    k_tolerance: float = 0.005,
    log: Callable[[str], None] = print,
) -> dict:
    started = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "experiments").mkdir(parents=True, exist_ok=True)

    df = assign_subsets(df_index, val_fraction, seed)
    df["relpath"] = [relative_path(p, category_dir) for p in df["filepath"]]
    subsets = {name: df[df["subset"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    log(
        "Particiones: "
        + ", ".join(f"{name}={len(sub)}" for name, sub in subsets.items())
    )

    sizes = sorted({c.preprocess.target_size for c in configs})
    base_cache = {
        size: {name: load_base_images(sub, size) for name, sub in subsets.items()} for size in sizes
    }
    mask_cache = {size: load_masks(subsets["test"], size) for size in sizes}
    log(f"Imágenes base cargadas en memoria ({len(df)} muestras, tamaños {sizes}).")

    all_results, all_scores, all_variance, all_proj = [], [], [], []
    for i, cfg in enumerate(configs, start=1):
        size = cfg.preprocess.target_size
        model, res, sc, var, proj = evaluate_config(
            cfg,
            base_cache[size],
            subsets,
            mask_cache[size],
            list(k_values),
            threshold_method,
            compute_pixel_auroc,
        )
        model.save(models_dir / "experiments" / f"{cfg.name}.pkl")
        all_results.append(res)
        all_scores.append(sc)
        all_variance.append(var)
        all_proj.append(proj)
        top = res[res["k"] > 0].sort_values("auroc", ascending=False).iloc[0]
        log(
            f"[{i:>2}/{len(configs)}] {cfg.name:<40} mejor k={int(top['k']):>3} "
            f"AUROC={top['auroc']:.3f} F1={top['f1']:.3f} ({res['time_fit_s'].iloc[0]:.2f}s fit)"
        )

    results = pd.concat(all_results, ignore_index=True)
    scores = pd.concat(all_scores, ignore_index=True)
    variance = pd.concat(all_variance, ignore_index=True)
    projections = pd.concat(all_proj, ignore_index=True)

    if selection_metric not in results:
        selection_metric = "auroc"
    best = select_best(results, selection_metric, k_tolerance)
    thresholds = threshold_comparison(scores, best["config"], int(best["k"]))

    results.to_csv(results_dir / "experiments.csv", index=False)
    scores.to_csv(results_dir / "scores.csv", index=False, float_format="%.6g")
    variance.to_csv(results_dir / "variance.csv", index=False, float_format="%.6g")
    projections.to_csv(results_dir / "projections.csv", index=False, float_format="%.6g")
    thresholds.to_csv(results_dir / "threshold_comparison.csv", index=False)

    final = PCAAnomalyDetector.load(models_dir / "experiments" / f"{best['config']}.pkl")
    final.default_k = int(best["k"])
    final.metadata.update(
        {
            "selected_k": int(best["k"]),
            "selection_metric": selection_metric,
            "k_tolerance": k_tolerance,
            "selected_auroc": float(best["auroc"]),
            "selected_f1": float(best["f1"]),
            "selected_threshold": float(best["threshold"]),
        }
    )
    final_path = final.save(models_dir / "pca_final.pkl")

    run_info = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "n_configs": len(configs),
        "k_values": list(k_values),
        "threshold_method": threshold_method,
        "val_fraction": val_fraction,
        "seed": seed,
        "selection_metric": selection_metric,
        "k_tolerance": k_tolerance,
        "partitions": {name: int(len(sub)) for name, sub in subsets.items()},
        "total_time_s": round(time.perf_counter() - started, 2),
        "best": {
            "config": best["config"],
            "k": int(best["k"]),
            "auroc": float(best["auroc"]),
            "pixel_auroc": float(best.get("pixel_auroc", float("nan"))),
            "f1": float(best["f1"]),
            "threshold": float(best["threshold"]),
            "explained_variance": float(best["explained_variance"]),
            "preprocess": asdict(final.preprocess_config),
            "standardize": bool(final.standardize),
        },
        "final_model": relative_path(str(final_path), results_dir.parent),
    }
    (results_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"Mejor configuración: {best['config']} con k={int(best['k'])} "
        f"(AUROC={best['auroc']:.3f}, F1={best['f1']:.3f}). Modelo final: {final_path}"
    )
    return run_info
