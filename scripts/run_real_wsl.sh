#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
environment="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}"
meta_source="$repo/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94"
display_libs="$repo/.vendor/wsl-ui-libs/usr/lib/x86_64-linux-gnu"

export PYTHONPATH="$meta_source${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
if [[ -d "$display_libs" ]]; then
    export LD_LIBRARY_PATH="$display_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

cd "$repo"
if [[ "${1:-}" == dashboard-analysis ]]; then
    shift
    exec "$environment/bin/python" -m scripts.dashboard_analysis "$@"
fi
exec "$environment/bin/python" -m shot_prototype "$@"
