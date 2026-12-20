#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
YOLO=".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"
MANIFEST_DIR="data/stage2/research_v2/manifests"
OUT="runs/stage3-real-v2"
PROTO="configs/protocol_25fps_real.yaml"
CACHE="$OUT/feature_cache"


PYTHON="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}/bin/python"
"$PYTHON" - "$MANIFEST_DIR/../dataset_summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    dataset = json.load(f)
gates = dataset.get("review_gates", {})
if not dataset.get("training_ready") or not gates or not all(g["passed"] for g in gates.values()):
    sys.exit("Missing or failed review gates. Preserve historical results and use a newly reviewed dataset.")
PY

echo "=== [1/3] Real-GPU Footage Audit (Validation Unseen Batters) ==="
bash scripts/run_real_wsl.sh audit-footage \
  --manifest "$MANIFEST_DIR/validation.jsonl" \
  --base-dir . \
  --backend real \
  --yolo-weights "$YOLO" \
  --output "$OUT/audit_val"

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
  --output "$OUT/ablations"

echo "=== [3/3] Real-GPU RQ2 Movement Analysis (Development Split) ==="
BUNDLE="$OUT/ablations/full_model.joblib"
if [ -f "$OUT/ablations/full_model_aux_dynamics.joblib" ]; then
  # Pick whichever candidate validation_selection.json selected, fallback to full_model.joblib
  SELECTED=$("$PYTHON" -c "import json; d=json.load(open('$OUT/ablations/validation_selection.json')); c=d.get('validation_candidate') or 'Full Model'; print(c.lower().replace(' + ','_').replace(' ','_'))")
  if [ -f "$OUT/ablations/${SELECTED}.joblib" ]; then
    BUNDLE="$OUT/ablations/${SELECTED}.joblib"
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
  --output "$OUT/movement"

echo "=== STAGE 3 REAL-GPU PIPELINE COMPLETE ==="
