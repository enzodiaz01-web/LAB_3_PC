from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.heatmap import HeatmapResult, generate_defect_heatmap
from src.pca_model import PCAAnomalyDetector
from src.preprocessing import preprocess_image

ROOT_DIR = Path(__file__).resolve().parent.parent
FINAL_MODEL_PATH = ROOT_DIR / "models" / "pca_final.pkl"
EXPERIMENT_MODELS_DIR = ROOT_DIR / "models" / "experiments"


@dataclass
class AnalysisResult:
    preprocessed: np.ndarray
    reconstructed: np.ndarray
    heatmap: HeatmapResult
    mse: float
    threshold: float
    k: int
    is_defective: bool

    @property
    def anomaly_score(self) -> float:
        return self.mse / self.threshold if self.threshold > 0 else float("inf")

    @property
    def verdict(self) -> str:
        return "DEFECTUOSA" if self.is_defective else "APROBADA"


def load_final_model(path: str | Path = FINAL_MODEL_PATH) -> PCAAnomalyDetector:
    return PCAAnomalyDetector.load(path)


def load_experiment_model(config_name: str, models_dir: str | Path = EXPERIMENT_MODELS_DIR) -> PCAAnomalyDetector:
    return PCAAnomalyDetector.load(Path(models_dir) / f"{config_name}.pkl")


def list_experiment_models(models_dir: str | Path = EXPERIMENT_MODELS_DIR) -> list[str]:
    return sorted(p.stem for p in Path(models_dir).glob("*.pkl"))


def analyze_image(
    model: PCAAnomalyDetector,
    image_bgr: np.ndarray,
    k: int | None = None,
    threshold: float | None = None,
) -> AnalysisResult:
    k_used = model.resolve_k(k)
    tau = model.get_threshold(k_used) if threshold is None else float(threshold)
    preprocessed = preprocess_image(image_bgr, model.preprocess_config)["final"]
    reconstructed = model.reconstruct_image(preprocessed, k_used)
    mse = float(model.reconstruction_errors(preprocessed.astype(np.float32).ravel() / 255.0, k_used)[0])
    heatmap = generate_defect_heatmap(preprocessed, reconstructed, threshold_mse=tau)
    return AnalysisResult(
        preprocessed=preprocessed,
        reconstructed=reconstructed,
        heatmap=heatmap,
        mse=mse,
        threshold=tau,
        k=k_used,
        is_defective=mse > tau,
    )
