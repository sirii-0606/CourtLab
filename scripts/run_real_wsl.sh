#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
environment="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}"
meta_source="$repo/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94"

export PYTHONPATH="$repo:$meta_source${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"

cd "$repo"
exec "$environment/bin/python" -m cricketlab "$@"
