from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.preprocessing import PreprocessConfig

EPS = 1e-8


@dataclass
class PCAAnomalyDetector:
    n_components: int | None = None
    standardize: bool = False
    preprocess_config: PreprocessConfig = field(default_factory=PreprocessConfig)
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    components_: np.ndarray | None = None
    eigenvalues_: np.ndarray | None = None
    total_variance_: float = 0.0
    n_samples_: int = 0
    n_features_: int = 0
    thresholds_: dict[int, float] = field(default_factory=dict)
    threshold_method: str = "p99"
    default_k: int | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def image_shape(self) -> tuple[int, int]:
        w, h = self.preprocess_config.target_size
        return (h, w)

    @property
    def max_components(self) -> int:
        return 0 if self.components_ is None else int(self.components_.shape[0])

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        if self.eigenvalues_ is None or self.total_variance_ <= 0:
            return np.empty(0, dtype=np.float64)
        return self.eigenvalues_ / self.total_variance_

    @property
    def cumulative_variance_ratio_(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio_)

    def _check_fitted(self) -> None:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("El modelo PCA no ha sido entrenado (llame a fit).")

    def resolve_k(self, k: int | None) -> int:
        self._check_fitted()
        if k is None:
            k = self.default_k if self.default_k is not None else self.max_components
        return int(np.clip(k, 0, self.max_components))

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def _destandardize(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.scale_ + self.mean_

    def fit(self, X: np.ndarray) -> "PCAAnomalyDetector":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"Se requiere una matriz (N, D) con N >= 2, recibido {X.shape}")

        n, d = X.shape
        self.n_samples_, self.n_features_ = n, d
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=1) if self.standardize else np.ones(d)
        self.scale_ = np.where(self.scale_ < EPS, 1.0, self.scale_)

        Z = self._standardize(X)
        gram = (Z @ Z.T) / (n - 1)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]

        valid = eigvals > EPS * max(1.0, float(eigvals[0]))
        eigvals, eigvecs = eigvals[valid], eigvecs[:, valid]

        components = (Z.T @ eigvecs) / np.sqrt(eigvals * (n - 1))
        components /= np.linalg.norm(components, axis=0, keepdims=True)

        signs = np.sign(components[np.abs(components).argmax(axis=0), np.arange(components.shape[1])])
        components *= np.where(signs == 0, 1.0, signs)

        self.total_variance_ = float(np.trace(gram))
        limit = components.shape[1] if self.n_components is None else min(self.n_components, components.shape[1])
        self.components_ = components[:, :limit].T.astype(np.float32)
        self.eigenvalues_ = eigvals[:limit].astype(np.float64)
        self.mean_ = self.mean_.astype(np.float32)
        self.scale_ = self.scale_.astype(np.float32)
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self.resolve_k(k)
        Z = self._standardize(np.atleast_2d(np.asarray(X, dtype=np.float32)))
        return Z @ self.components_[:k].T

    def inverse_transform(self, scores: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self.resolve_k(k)
        scores = np.atleast_2d(scores)[:, :k]
        return self._destandardize(scores @ self.components_[:k])

    def reconstruct(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self.resolve_k(k)
        return self.inverse_transform(self.transform(X, k), k)

    def reconstruction_errors(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        X_hat = np.clip(self.reconstruct(X, k), 0.0, 1.0)
        return np.mean((X - X_hat) ** 2, axis=1)

    def reconstruction_errors_by_k(self, X: np.ndarray, ks: list[int]) -> dict[int, np.ndarray]:
        self._check_fitted()
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        k_max = self.resolve_k(max(ks))
        scores = self.transform(X, k_max)
        results: dict[int, np.ndarray] = {}
        for k in sorted(set(ks)):
            kk = min(int(k), k_max)
            X_hat = np.clip(self._destandardize(scores[:, :kk] @ self.components_[:kk]), 0.0, 1.0)
            results[int(k)] = np.mean((X - X_hat) ** 2, axis=1)
        return results

    def n_components_for_variance(self, target: float = 0.95) -> int:
        cumulative = self.cumulative_variance_ratio_
        if cumulative.size == 0:
            return 0
        idx = int(np.searchsorted(cumulative, target) + 1)
        return min(idx, cumulative.size)

    def fit_threshold(self, errors_normal: np.ndarray, k: int, method: str | None = None) -> float:
        method = method or self.threshold_method
        threshold = compute_threshold(errors_normal, method)
        self.thresholds_[int(k)] = threshold
        return threshold

    def get_threshold(self, k: int | None = None) -> float:
        k = self.resolve_k(k)
        if not self.thresholds_:
            raise RuntimeError("No hay umbrales calibrados (llame a fit_threshold).")
        if k in self.thresholds_:
            return self.thresholds_[k]
        available = np.array(sorted(self.thresholds_))
        nearest = int(available[np.argmin(np.abs(available - k))])
        return self.thresholds_[nearest]

    def predict(
        self, X: np.ndarray, k: int | None = None, threshold: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        errors = self.reconstruction_errors(X, k)
        tau = self.get_threshold(k) if threshold is None else float(threshold)
        return errors, errors > tau

    def vector_to_image(self, vector: np.ndarray) -> np.ndarray:
        img = np.clip(np.asarray(vector, dtype=np.float32).reshape(self.image_shape), 0.0, 1.0)
        return (img * 255.0).astype(np.uint8)

    def reconstruct_image(self, image_2d: np.ndarray, k: int | None = None) -> np.ndarray:
        vec = image_2d.astype(np.float32).ravel() / 255.0
        return self.vector_to_image(self.reconstruct(vec, k)[0])

    def eigenimage(self, index: int) -> np.ndarray:
        self._check_fitted()
        comp = self.components_[index].reshape(self.image_shape)
        lo, hi = float(comp.min()), float(comp.max())
        norm = (comp - lo) / (hi - lo) if hi > lo else np.zeros_like(comp)
        return (norm * 255.0).astype(np.uint8)

    def mean_image(self) -> np.ndarray:
        self._check_fitted()
        return self.vector_to_image(self.mean_)

    def truncated(self, k_max: int) -> "PCAAnomalyDetector":
        self._check_fitted()
        k_max = self.resolve_k(k_max)
        clone = PCAAnomalyDetector(
            n_components=k_max,
            standardize=self.standardize,
            preprocess_config=self.preprocess_config,
            mean_=self.mean_,
            scale_=self.scale_,
            components_=self.components_[:k_max].copy(),
            eigenvalues_=self.eigenvalues_[:k_max].copy(),
            total_variance_=self.total_variance_,
            n_samples_=self.n_samples_,
            n_features_=self.n_features_,
            thresholds_={k: v for k, v in self.thresholds_.items() if k <= k_max},
            threshold_method=self.threshold_method,
            default_k=None if self.default_k is None else min(self.default_k, k_max),
            metadata=dict(self.metadata),
        )
        return clone

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @staticmethod
    def load(path: str | Path) -> "PCAAnomalyDetector":
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, PCAAnomalyDetector):
            raise TypeError(f"El archivo {path} no contiene un PCAAnomalyDetector")
        return model


THRESHOLD_METHODS = ("p95", "p99", "max", "3sigma", "iqr")


def compute_threshold(errors_normal: np.ndarray, method: str = "p99") -> float:
    e = np.asarray(errors_normal, dtype=np.float64)
    if e.size == 0:
        raise ValueError("Se requieren errores de piezas normales para calibrar el umbral.")
    if method == "p95":
        return float(np.percentile(e, 95))
    if method == "p99":
        return float(np.percentile(e, 99))
    if method == "max":
        return float(e.max())
    if method == "3sigma":
        return float(e.mean() + 3.0 * e.std(ddof=1 if e.size > 1 else 0))
    if method == "iqr":
        q1, q3 = np.percentile(e, [25, 75])
        return float(q3 + 1.5 * (q3 - q1))
    raise ValueError(f"Método de umbral desconocido: {method}. Opciones: {THRESHOLD_METHODS}")
