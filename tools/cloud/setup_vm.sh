#!/usr/bin/env bash
# One-time setup on a rented Linux GPU machine. Run from the unpacked project folder:
#   bash tools/cloud/setup_vm.sh
# Makes .venv, installs PyTorch (CUDA 12.6 build) and the packages in requirements.txt, then checks the machine.
set -euo pipefail
cd "$(dirname "$0")/../.."

echo "== machine"
echo "CPU threads: $(nproc)"
free -g | sed -n 1,2p
df -h . | tail -1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "no NVIDIA GPU visible"; exit 1; }

PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 10), "need Python 3.10 or newer, found " + sys.version'
if [ ! -d .venv ]; then
  $PY -m venv .venv || { echo "venv failed; on Ubuntu run: apt-get install -y python3-venv"; exit 1; }
fi
. .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r tools/cloud/requirements.txt
mkdir -p results runs
python -I tools/cloud/check_vm.py
