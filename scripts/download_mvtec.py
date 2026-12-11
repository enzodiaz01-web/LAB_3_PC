"""Descarga y preparación de la categoría `metal_nut` del dataset MVTec AD.

Descarga los archivos directamente desde el repositorio público en Hugging Face
(`MSherbinii/mvtec-ad-metal-nut`), respetando la estructura oficial de MVTec AD
(`train/`, `test/`, `ground_truth/`), y genera un índice tabular en CSV usando Pandas.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import build_dataset_index  # noqa: E402

REPO_ID = "MSherbinii/mvtec-ad-metal-nut"
CATEGORY = "metal_nut"
API_BASE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
RAW_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"


def _read_url(url: str, timeout: int, retries: int = 6) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            wait = float(exc.headers.get("Retry-After") or 2 ** (attempt + 2))
            time.sleep(min(wait, 120.0))
    raise RuntimeError(f"No se pudo descargar {url}")


def _fetch_json(url: str) -> list[dict]:
    return json.loads(_read_url(url, timeout=30).decode("utf-8"))


def list_repo_files(subpath: str = CATEGORY) -> list[str]:
    """Lista recursivamente todos los archivos bajo `subpath` en Hugging Face."""
    files: list[str] = []
    entries = _fetch_json(f"{API_BASE}/{urllib.parse.quote(subpath)}")
    for entry in entries:
        if entry["type"] == "file":
            files.append(entry["path"])
        elif entry["type"] == "directory":
            files.extend(list_repo_files(entry["path"]))
    return files


def download_file(repo_path: str, dest_root: Path) -> Path:
    """Descarga un archivo individual si no existe o está vacío."""
    local_path = dest_root / repo_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RAW_BASE}/{urllib.parse.quote(repo_path)}"
    content = _read_url(url, timeout=60)
    with open(local_path, "wb") as f:
        f.write(content)
    return local_path


def download_mvtec_metal_nut(
    data_dir: Path = ROOT_DIR / "data" / "mvtec_ad",
    max_workers: int = 8,
) -> Path:
    """Descarga la categoría `metal_nut` y genera su índice CSV en `data/processed`."""
    print(f"Consultando archivos de '{CATEGORY}' en {REPO_ID}...")
    files = list_repo_files(CATEGORY)
    print(f"Total de archivos encontrados: {len(files)}")

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_file, f, data_dir) for f in files]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()
            completed += 1
            if completed % 50 == 0 or completed == len(files):
                print(f"Progreso descarga: {completed}/{len(files)}")

    category_dir = data_dir / CATEGORY
    df_index = build_dataset_index(category_dir)
    processed_dir = ROOT_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    index_csv = processed_dir / f"{CATEGORY}_index.csv"
    df_index.to_csv(index_csv, index=False)

    print(f"Dataset listo en: {category_dir}")
    print(f"Índice generado en: {index_csv} ({len(df_index)} registros)")
    print(df_index.groupby(["split", "defect_type"]).size().to_string())
    return category_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga MVTec AD (metal_nut)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "data" / "mvtec_ad",
        help="Carpeta destino donde se guardará la categoría metal_nut.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Número de hilos paralelos para la descarga.",
    )
    args = parser.parse_args()
    download_mvtec_metal_nut(data_dir=args.data_dir, max_workers=args.workers)


if __name__ == "__main__":
    main()
