#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

if [ ! -d data/mvtec_ad/metal_nut ]; then
    python scripts/download_mvtec.py --workers 2
fi

mkdir -p logs
LOG="logs/experimentos_$(date +%Y%m%d_%H%M%S).log"
{
    echo "Servidor: $(hostname)"
    echo "Fecha: $(date)"
    echo "CPU: $(nproc) núcleos"
    free -h 2>/dev/null || true
    echo
} | tee "$LOG"

python -u scripts/run_experiments.py "$@" 2>&1 | tee -a "$LOG"
python -m unittest discover -s tests 2>&1 | tee -a "$LOG"
echo "Log guardado en $LOG"
