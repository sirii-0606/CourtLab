#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
port="${PITCHLAB_PORT:-8780}"

export HF_HUB_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$repo/.models}"
export PITCHLAB_ANNOTATION_MANIFEST="$repo/data/human_v1/queue.jsonl"
export PITCHLAB_JOBS_DIR="$repo/runs/human_v1/studio_jobs"
export PITCHLAB_DEFAULT_REVIEWER_ID="${PITCHLAB_DEFAULT_REVIEWER_ID:-human_reviewer_01}"
mkdir -p "$PITCHLAB_JOBS_DIR"

echo "PitchLab human_v1 Studio (Real GPU: SAM 3D Body + YOLO + C01 Technique + 1,340-clip DINOv3 Shot Specialist)"
echo "Open in browser: http://127.0.0.1:${port}/"
exec bash "$repo/scripts/run_real_wsl.sh" serve \
  --host 127.0.0.1 \
  --port "$port" \
  --artifacts-dir "$repo/runs/human_v1/dashboard_c01" \
  --bundle "$repo/runs/human_v1/bundles/pitchlab_human_v1_c01_shot_specialist.joblib" \
  "$@"
