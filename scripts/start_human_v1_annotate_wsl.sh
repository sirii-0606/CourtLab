#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
port="${PITCHLAB_PORT:-8779}"

export PITCHLAB_ANNOTATION_MANIFEST="$repo/data/human_v1/queue.jsonl"
export PITCHLAB_JOBS_DIR="$repo/runs/human_v1_reviews"
export PITCHLAB_DEFAULT_REVIEWER_ID="${PITCHLAB_DEFAULT_REVIEWER_ID:-human_reviewer_01}"
mkdir -p "$PITCHLAB_JOBS_DIR"

echo "PitchLab Human Annotation Studio (human_v1: 220 blinded clips · reviewer: ${PITCHLAB_DEFAULT_REVIEWER_ID})"
echo "Open in browser: http://127.0.0.1:${port}/#annotate"
exec bash "$repo/scripts/run_real_wsl.sh" serve --host 127.0.0.1 --port "$port" "$@"
