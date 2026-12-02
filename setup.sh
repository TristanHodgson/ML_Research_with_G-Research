#!/usr/bin/env bash
# Create the Python environment for this project (plain venv + pip).
#
#   ./setup.sh cpu        # laptop / CI: CPU-only torch (small download)
#   ./setup.sh gpu        # CUDA box: torch built for CUDA 12.8 (needs NVIDIA driver >= 570)
#
# Then:  source .venv/bin/activate
#
# torch is installed first, from the PyTorch index that matches the machine. A plain
# `pip install torch` would pull PyPI's default build (CUDA 13, ~3 GB), which is wrong for a
# laptop and needs a newer driver than most rented GPUs have.
# Override the interpreter with PYTHON=python3.12 ./setup.sh gpu, or the venv location with VENV=...
set -euo pipefail

TARGET="${1:-}"
TORCH_VERSION="2.11.0"
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

case "$TARGET" in
  cpu) INDEX="https://download.pytorch.org/whl/cpu";   EXTRAS="dev,analysis" ;;
  gpu) INDEX="https://download.pytorch.org/whl/cu128"; EXTRAS="dev,analysis,gpu" ;;
  *)   echo "usage: $0 cpu|gpu" >&2; exit 2 ;;
esac

cd "$(dirname "$0")"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "need Python >= 3.11"'
"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "torch==$TORCH_VERSION" --index-url "$INDEX"
"$VENV/bin/python" -m pip install -e ".[$EXTRAS]"

# Record exactly what was installed (env.json in every run also records package versions).
"$VENV/bin/python" -m pip freeze --exclude-editable > "$VENV/requirements-frozen.txt"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo
echo "Done. Activate with:  source $VENV/bin/activate"
