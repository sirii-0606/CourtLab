#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
uv_bin="${SAM3D_UV_BIN:-uv}"
environment="${SAM3D_REAL_ENV:-$HOME/.venvs/sam3d-pilot}"
meta_source="$repo/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94"
wheelhouse="${SAM3D_WHEELHOUSE:-}"

test -d "$meta_source/sam_3d_body" || {
    printf '%s\n' "Place the pinned Meta source in $meta_source before running this script." >&2
    exit 1
}

"$uv_bin" python install 3.11
"$uv_bin" venv --allow-existing --python 3.11 "$environment"
shopt -s nullglob
staged=("$repo"/.vendor/wheels/{numpy,pillow,sympy}-*.whl)
if (( ${#staged[@]} == 3 )); then
    "$uv_bin" pip install --python "$environment/bin/python" --no-index --no-deps "${staged[@]}"
else
    "$uv_bin" pip install --python "$environment/bin/python" 'numpy<3' pillow 'sympy>=1.13.3'
fi
"$uv_bin" pip install --python "$environment/bin/python" \
    --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0' 'torchvision==0.23.0'
if [[ -n "$wheelhouse" ]]; then
    "$uv_bin" pip install --python "$environment/bin/python" --offline --no-index \
        --find-links "$wheelhouse" -r "$repo/requirements-real.txt"
else
    "$uv_bin" pip install --python "$environment/bin/python" -r "$repo/requirements-real.txt"
fi

PYTHONPATH="$repo:$meta_source" "$environment/bin/python" -c \
    'import cricketlab, torch; from sam_3d_body import SAM3DBodyEstimator; from transformers import DINOv3ViTModel; from ultralytics import YOLO; assert torch.cuda.is_available(), "CUDA is unavailable"; print("PitchLab", cricketlab.__version__, "CUDA runtime:", torch.cuda.get_device_name(0))'
printf '%s\n' "PitchLab real GPU environment: $environment"
