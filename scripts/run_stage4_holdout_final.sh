#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
YOLO=".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"
MANIFEST_DIR="data/stage2/research_v2/manifests"
PROTO="configs/protocol_25fps_real.yaml"
CACHE="runs/stage3-real-v2/feature_cache"
OUT="runs/stage4-holdout-final"

if [[ -e "$OUT" ]]; then
  echo "Final holdout output already exists. Refusing to reopen the evaluated holdout." >&2
  exit 1
fi

PYTHON="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}/bin/python"
"$PYTHON" - "$MANIFEST_DIR/../dataset_summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    dataset = json.load(f)
gates = dataset.get("review_gates", {})
if not dataset.get("training_ready") or not gates or not all(g["passed"] for g in gates.values()):
    sys.exit("Missing or failed review gates. Preserve historical results and use a newly reviewed dataset.")
PY

mkdir "$OUT"
mkdir "$OUT/dashboard"

echo "=== [1/2] Single Final Holdout Ablation on Sealed Test (15 clips / 10 unseen batters) ==="
bash scripts/run_real_wsl.sh ablate \
  --train "$MANIFEST_DIR/train.jsonl" \
  --val "$MANIFEST_DIR/validation.jsonl" \
  --test "$MANIFEST_DIR/test.jsonl" \
  --base-dir . \
  --backend real \
  --enable-dino \
  --protocol "$PROTO" \
  --epochs 28 \
  --device cuda \
  --yolo-weights "$YOLO" \
  --feature-cache "$CACHE" \
  --output "$OUT/ablations"

echo "=== [2/2] Generate Full Telemetry, Frames, and Plots for Dashboard ==="
SELECTED=$("$PYTHON" -c "import json; d=json.load(open('$OUT/ablations/validation_selection.json')); c=d.get('validation_candidate'); c or exit('No eligible validation candidate.'); print(c.lower().replace(' + ','_').replace(' ','_'))")
BUNDLE="$OUT/ablations/${SELECTED}.joblib"
echo "Selected frozen validation winner bundle: $BUNDLE"

bash scripts/run_real_wsl.sh evaluate \
  --manifest "$MANIFEST_DIR/test.jsonl" \
  --base-dir . \
  --bundle "$BUNDLE" \
  --collect-telemetry \
  --enforce-fps-floor \
  --feature-cache "$CACHE" \
  --output "$OUT/dashboard"

cp "$OUT/ablations/ablations.json" "$OUT/dashboard/ablations.json"
cp "$OUT/ablations/validation_selection.json" "$OUT/dashboard/validation_selection.json"
if [ -f "runs/stage3-real-v2/movement/movement_analysis.json" ]; then
  cp "runs/stage3-real-v2/movement/movement_analysis.json" "$OUT/dashboard/movement_analysis.json"
fi
if [ -f "runs/stage3-real-v2/movement/movement_deviations.png" ]; then
  cp "runs/stage3-real-v2/movement/movement_deviations.png" "$OUT/dashboard/movement_deviations.png"
fi

echo "=== STAGE 4 FINAL HOLDOUT EVALUATION COMPLETE ==="
