# Deploying PitchLab on Vercel + Modal Cloud GPU

Vercel serves the PitchLab static dashboard (`web/`) and lightweight proxy gateway (`api/runtime.js`, `api/proxy.js`), while [Modal](https://modal.com) runs the FastAPI + CUDA GPU worker (`SAM 3D Body` + optional `DINOv3` + causal `TCN` + `imageio-ffmpeg` H.264 playback).

## 1. Deploy the Modal GPU Worker

```powershell
python -m pip install modal
python -m modal setup
python -m modal secret create pitch-lab-secrets HF_TOKEN=hf_YOUR_TOKEN_HERE
python -m modal deploy deploy/modal_worker.py
python -m modal run deploy/modal_worker.py::warmup
```

Copy the deployed `web` URL (e.g. `https://<workspace>--pitch-lab-web.modal.run`).

Optional Modal environment overrides (`PITCHLAB_*` preferred; legacy `CRICKETLAB_*` fallbacks remain supported):
- `PITCHLAB_MODAL_APP` (default `pitch-lab`)
- `PITCHLAB_MODAL_VOLUME` (default `pitch-lab-data`)
- `PITCHLAB_MODAL_GPU` (default `L4`)
- `PITCHLAB_MODAL_SECRET` (default `pitch-lab-secrets`)

Optionally sync your local pilot artifacts and uploaded jobs:

```powershell
python deploy/sync_modal_volume.py
```

## 2. Deploy the Frontend on Vercel

1. Import this repository in Vercel (`vercel.json` sets `"buildCommand": null` and `"outputDirectory": "web"`).
2. Add environment variable:
   - `PITCHLAB_BACKEND_URL` = your Modal `web` URL (no trailing slash). Legacy `CRICKETLAB_BACKEND_URL` is also supported as a fallback.
3. Deploy. If `PITCHLAB_BACKEND_URL` is omitted, `api/proxy.js` falls back cleanly to the bundled `artifacts/cricket-pilot` evaluation, ablations, and frame telemetry.
