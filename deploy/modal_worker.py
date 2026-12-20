"""Modal Cloud GPU backend for PitchLab (SAM 3D Body + optional DINOv3 + FastAPI)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import modal


APP_NAME = os.environ.get("PITCHLAB_MODAL_APP") or os.environ.get("CRICKETLAB_MODAL_APP") or "pitch-lab"
VOLUME_NAME = os.environ.get("PITCHLAB_MODAL_VOLUME") or os.environ.get("CRICKETLAB_MODAL_VOLUME") or "pitch-lab-data"
GPU_TYPE = os.environ.get("PITCHLAB_MODAL_GPU") or os.environ.get("CRICKETLAB_MODAL_GPU") or "L4"
SECRET_NAME = os.environ.get("PITCHLAB_MODAL_SECRET") or os.environ.get("CRICKETLAB_MODAL_SECRET") or "pitch-lab-secrets"

ROOT_DIR = Path(__file__).resolve().parents[1]
META_COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"
REMOTE_APP = "/app"
REMOTE_VOL = "/vol"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(SECRET_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libsm6", "libice6", "git")
    .pip_install("numpy<3", "pillow", "sympy>=1.13.3")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "scikit-learn>=1.6,<2",
        "umap-learn>=0.5.7,<1",
        "matplotlib>=3.9,<4",
        "opencv-python-headless>=4.10,<6",
        "imageio-ffmpeg>=0.5,<1",
        "joblib>=1.4,<2",
        "pydantic>=2.6,<3",
        "pyyaml>=6,<7",
        "fastapi>=0.109,<1",
        "uvicorn>=0.27,<1",
        "python-multipart>=0.0.9",
        "transformers==4.56.2",
        "huggingface-hub>=0.34,<1",
        "pytorch-lightning>=2.5,<3",
        "braceexpand",
        "einops",
        "ftfy",
        "omegaconf",
        "roma",
        "termcolor",
        "timm",
        "yacs",
    )
    .run_commands(
        f"mkdir -p {REMOTE_APP}/.vendor",
        f"git clone https://github.com/facebookresearch/sam-3d-body.git {REMOTE_APP}/.vendor/sam-3d-body-{META_COMMIT}",
        f"git -C {REMOTE_APP}/.vendor/sam-3d-body-{META_COMMIT} checkout {META_COMMIT}",
    )
    .env({
        "PYTHONPATH": f"{REMOTE_APP}:{REMOTE_APP}/.vendor/sam-3d-body-{META_COMMIT}",
        "HF_HOME": f"{REMOTE_VOL}/hf-cache",
        "TORCH_HOME": f"{REMOTE_VOL}/torch-home",
        "PITCHLAB_JOBS_DIR": f"{REMOTE_VOL}/jobs",
        "PITCHLAB_ARTIFACTS_DIR": f"{REMOTE_APP}/artifacts/cricket-pilot",
        "CRICKETLAB_JOBS_DIR": f"{REMOTE_VOL}/jobs",
        "CRICKETLAB_ARTIFACTS_DIR": f"{REMOTE_APP}/artifacts/cricket-pilot",
        "OPENBLAS_NUM_THREADS": "3",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(ROOT_DIR / "cricketlab", remote_path=f"{REMOTE_APP}/cricketlab")
    .add_local_dir(ROOT_DIR / "configs", remote_path=f"{REMOTE_APP}/configs")
    .add_local_dir(ROOT_DIR / "web", remote_path=f"{REMOTE_APP}/web")
)

if (ROOT_DIR / "artifacts" / "cricket-pilot").is_dir():
    image = image.add_local_dir(
        ROOT_DIR / "artifacts" / "cricket-pilot",
        remote_path=f"{REMOTE_APP}/artifacts/cricket-pilot",
    )

app = modal.App(APP_NAME, image=image)


def _configure_paths() -> None:
    if REMOTE_APP not in sys.path:
        sys.path.insert(0, REMOTE_APP)
    vendor = f"{REMOTE_APP}/.vendor/sam-3d-body-{META_COMMIT}"
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    os.chdir(REMOTE_APP)
    for folder in (
        Path(f"{REMOTE_VOL}/jobs"),
        Path(f"{REMOTE_VOL}/hf-cache"),
        Path(f"{REMOTE_VOL}/torch-home"),
    ):
        folder.mkdir(parents=True, exist_ok=True)


@app.function(
    gpu=GPU_TYPE,
    timeout=600,
    scaledown_window=180,
    volumes={REMOTE_VOL: volume},
    secrets=[hf_secret],
)
@modal.asgi_app()
def web():
    _configure_paths()
    from cricketlab.api import create_app

    vol_artifacts = Path(f"{REMOTE_VOL}/cricket-pilot")
    artifacts = vol_artifacts if (vol_artifacts / "evaluation.json").is_file() else Path(f"{REMOTE_APP}/artifacts/cricket-pilot")
    return create_app(artifacts_dir=artifacts, jobs_dir=Path(f"{REMOTE_VOL}/jobs"))


@app.function(gpu=GPU_TYPE, timeout=600, volumes={REMOTE_VOL: volume}, secrets=[hf_secret])
def warmup_models() -> dict:
    _configure_paths()
    from cricketlab.pose import Sam3DBodyAdapter

    adapter = Sam3DBodyAdapter()
    _ = adapter.estimator
    volume.commit()
    return {"ok": True, "gpu": GPU_TYPE}


@app.local_entrypoint()
def warmup():
    """Pre-download SAM 3D Body checkpoints into the persistent Modal Volume."""
    print(warmup_models.remote())
