#!/usr/bin/env bash
# Run inside an instance you have already rented. Does not create/rent instances.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${VRR_PYTHON:-python3}"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Explicit CUDA wheel prevents accidental CPU-only PyTorch on a fresh host.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[ml,gpu]'
python -m pip check
vrr doctor --require-cuda
python -m unittest discover -s tests -v
printf '\nSetup complete. Activate with: source .venv/bin/activate\n'
