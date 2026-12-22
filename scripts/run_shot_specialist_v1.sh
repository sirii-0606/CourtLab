#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
export PYTHONPATH="$repo:$repo/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}/bin/python"

exec "$PYTHON" -m scripts.train_shot_specialist_v1
