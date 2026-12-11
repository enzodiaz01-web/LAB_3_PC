from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import build_dataset_index
from src.experiments import (
    DEFAULT_FEATURES,
    DEFAULT_K_VALUES,
    DEFAULT_NOISE_FILTERS,
    build_config_grid,
    run_experiments,
)
from src.pca_model import THRESHOLD_METHODS
from src.preprocessing import PreprocessConfig


def _bool_list(values: list[str]) -> list[bool]:
    mapping = {"true": True, "1": True, "si": True, "false": False, "0": False, "no": False}
    return [mapping[v.lower()] for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experimentos PCA para detección de anomalías en MVTec AD (filtros × k)."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data" / "mvtec_ad" / "metal_nut")
    parser.add_argument("--results-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--noise", nargs="+", default=list(DEFAULT_NOISE_FILTERS), choices=["none", "gaussian", "median"])
    parser.add_argument("--clahe", nargs="+", default=["false", "true"])
    parser.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES), choices=list(DEFAULT_FEATURES))
    parser.add_argument("--standardize", nargs="+", default=["false", "true"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--threshold-method", default="p99", choices=list(THRESHOLD_METHODS))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-metric", default="combined_auroc", choices=["combined_auroc", "auroc", "f1", "balanced_accuracy", "pixel_auroc"])
    parser.add_argument("--k-tolerance", type=float, default=0.005, help="Se elige el menor k cuya métrica esté a esta distancia del máximo.")
    parser.add_argument("--no-pixel-auroc", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Grilla reducida para pruebas rápidas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.noise, args.clahe, args.features, args.standardize = ["gaussian"], ["true"], ["none", "sobel"], ["false"]
        args.k_values = [0, 5, 20, 50]

    configs = build_config_grid(
        noise_filters=args.noise,
        clahe_options=_bool_list(args.clahe),
        feature_modes=args.features,
        standardize_options=_bool_list(args.standardize),
        base=PreprocessConfig(target_size=(args.image_size, args.image_size)),
    )
    print(f"Indexando dataset en {args.data_dir} ...")
    df_index = build_dataset_index(args.data_dir)
    print(f"{len(df_index)} imágenes | {len(configs)} configuraciones | k = {args.k_values}")

    run_experiments(
        df_index=df_index,
        category_dir=args.data_dir,
        configs=configs,
        k_values=sorted(set(args.k_values)),
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        threshold_method=args.threshold_method,
        val_fraction=args.val_fraction,
        seed=args.seed,
        compute_pixel_auroc=not args.no_pixel_auroc,
        selection_metric=args.selection_metric,
        k_tolerance=args.k_tolerance,
    )


if __name__ == "__main__":
    main()
