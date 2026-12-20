#!/usr/bin/env bash
# Wait for the frozen control and replay training. Safe to rerun after interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
export TORCH_HOME=.models HF_HUB_OFFLINE=1
export PYTHONPATH=.:.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94
python_bin="$HOME/.venvs/sam3d-pilot/bin/python"
out=artifacts/batter-refresh
for ((i=0; i<240; ++i)); do
    if [[ -s "$out/base/summary.json" && -s "$out/offline_validation.json" ]]; then
        "$python_bin" -u -m scripts.extract_batter --enable-dino --external
        "$python_bin" -u -m scripts.compare_batter
        "$python_bin" -u -m scripts.batter_replay --enable-dino --external
        echo 'Finished both evaluations'
        exit 0
    fi
    sleep 10
done
echo 'Timed out waiting for control or replay. Check runs/batter-base.log and runs/batter-replay.log.' >&2
exit 1
