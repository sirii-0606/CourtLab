#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
YOLO=".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"
TEST_MANIFEST="data/human_v1/splits/test.jsonl"
OUT="runs/human_v1/sealed_test_final"

if [ -f "$OUT/sealed_test_summary.json" ]; then
  echo "Refusing to reopen already-evaluated sealed holdout at $OUT" >&2
  exit 1
fi

echo "=== [1/2] Real-GPU Footage Audit on Sealed Test (41 clips / 20 unseen batters) ==="
if [ ! -f "$OUT/audit_test/audit_report.json" ]; then
  bash scripts/run_real_wsl.sh audit-footage \
    --manifest "$TEST_MANIFEST" \
    --base-dir . \
    --backend real \
    --yolo-weights "$YOLO" \
    --output "$OUT/audit_test"
fi

echo "=== [2/2] Single-Shot Sealed Test Evaluation + Real-Video Causality Check ==="
PYTHON="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}/bin/python"
export PYTHONPATH="$repo:$repo/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -m scripts.eval_human_v1_sealed_test

echo "=== SEALED TEST EVALUATION COMPLETE ==="
