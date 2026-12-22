#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
YOLO=".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"
MANIFEST_DIR="data/human_v1/splits"
PROTO="configs/protocol_25fps_real.yaml"
OUT="runs/human_v1"
CACHE="$OUT/feature_cache"

mkdir -p "$OUT" "$CACHE"

echo "=== [0/3] GPU & Environment Check ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

echo "=== [1/3] Real-GPU Footage Audit (Validation: 33 unseen-batter clips) ==="
if [ -f "$OUT/audit_val/audit_report.json" ]; then
  echo "Skipping audit-footage (already completed at $OUT/audit_val/audit_report.json)"
else
  bash scripts/run_real_wsl.sh audit-footage \
    --manifest "$MANIFEST_DIR/validation.jsonl" \
    --base-dir . \
    --backend real \
    --yolo-weights "$YOLO" \
    --output "$OUT/audit_val"
fi

echo "=== [2/3] Real-GPU Validation-Only Ablations (Baselines 0/0b/0m/1-5 + Full + Aux Dynamics) ==="
bash scripts/run_real_wsl.sh ablate \
  --train "$MANIFEST_DIR/train.jsonl" \
  --val "$MANIFEST_DIR/validation.jsonl" \
  --base-dir . \
  --backend real \
  --enable-dino \
  --protocol "$PROTO" \
  --validation-only \
  --epochs 28 \
  --device cuda \
  --yolo-weights "$YOLO" \
  --feature-cache "$CACHE" \
  --output "$OUT/ablations_val"

echo "=== [3/3] Real-GPU RQ2 Movement Analysis (Training Split) ==="
PYTHON="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}/bin/python"
BUNDLE="$OUT/ablations_val/full_model.joblib"
if [ -f "$OUT/ablations_val/validation_selection.json" ]; then
  SELECTED=$("$PYTHON" -c "import json; d=json.load(open('$OUT/ablations_val/validation_selection.json')); c=d.get('validation_candidate') or 'Full Model'; print(c.lower().replace(' + ','_').replace(' ','_'))")
  if [ -f "$OUT/ablations_val/${SELECTED}.joblib" ]; then
    BUNDLE="$OUT/ablations_val/${SELECTED}.joblib"
  fi
fi
bash scripts/run_real_wsl.sh movement-analysis \
  --manifest "$MANIFEST_DIR/train.jsonl" \
  --base-dir . \
  --backend real \
  --protocol "$PROTO" \
  --bundle "$BUNDLE" \
  --feature-cache "$CACHE" \
  --yolo-weights "$YOLO" \
  --output "$OUT/movement_dev"

echo "=== HUMAN_V1 REAL-GPU DEVELOPMENT PIPELINE COMPLETE ==="
