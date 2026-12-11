from __future__ import annotations

import numpy as np
import pandas as pd

EPS_T = 1e-12


def _as_arrays(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"Dimensiones distintas: y={y.shape}, scores={s.shape}")
    return y, s


def roc_auc(y_true, scores) -> float:
    y, s = _as_arrays(y_true, scores)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(y_true, scores) -> pd.DataFrame:
    y, s = _as_arrays(y_true, scores)
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    distinct = np.r_[np.where(np.diff(s_sorted))[0], y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (1 + distinct) - tps
    n_pos, n_neg = max(int(y.sum()), 1), max(int((~y).sum()), 1)
    return pd.DataFrame(
        {
            "threshold": np.r_[np.inf, s_sorted[distinct]],
            "fpr": np.r_[0.0, fps / n_neg],
            "tpr": np.r_[0.0, tps / n_pos],
        }
    )


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return {
        "tp": int(np.sum(y & p)),
        "fp": int(np.sum(~y & p)),
        "tn": int(np.sum(~y & ~p)),
        "fn": int(np.sum(y & ~p)),
    }


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    c = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        **c,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2.0,
    }


def best_threshold(y_true, scores, criterion: str = "f1") -> tuple[float, float]:
    y, s = _as_arrays(y_true, scores)
    candidates = np.unique(s)
    if candidates.size == 0:
        return float("nan"), float("nan")
    mids = np.r_[candidates[0] - EPS_T, (candidates[:-1] + candidates[1:]) / 2.0]
    best_tau, best_value = float(mids[0]), -np.inf
    for tau in mids:
        m = classification_metrics(y, s > tau)
        value = m["f1"] if criterion == "f1" else m["recall"] + m["specificity"] - 1.0
        if value > best_value:
            best_tau, best_value = float(tau), float(value)
    return best_tau, best_value


def pixel_auroc(error_maps: list[np.ndarray], masks: list[np.ndarray], max_pixels: int = 2_000_000) -> float:
    if not error_maps:
        return float("nan")
    scores = np.concatenate([e.ravel() for e in error_maps]).astype(np.float32)
    labels = np.concatenate([(m > 0).ravel() for m in masks])
    if scores.size > max_pixels:
        idx = np.random.default_rng(0).choice(scores.size, max_pixels, replace=False)
        scores, labels = scores[idx], labels[idx]
    return roc_auc(labels, scores)
