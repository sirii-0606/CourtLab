# Deploying Court Lab on Vercel + Modal Cloud GPU

Vercel hosts the public web dashboard (`web/`) and lightweight API gateway (`api/runtime.js`, `api/proxy.js`), while [Modal](https://modal.com) runs the CUDA GPU inference pipeline (`SAM 3D Body` + `DINOv3` + `SSDLite` + `imageio-ffmpeg` playback encoding) on demand and scales to zero when idle.

Why a GPU worker is required:
- Meta's `SAM 3D Body` (`facebook/sam-3d-body-dinov3`) and `DINOv3` require CUDA and several gigabytes of model weights, exceeding Vercel Serverless Function limits (no GPU, 250 MB bundle limit, 4.5 MB request body limit).
- With `COURT_LAB_BACKEND_URL` configured on Vercel, the browser uploads MP4s up to 200 MiB directly to your Modal endpoint, polls live SAM 3D pose frames, streams H.264 playback, opens the Explainability Studio, and can rerun the held-out test set.

## 1. Deploy the Modal Cloud GPU Backend

1. Install and authenticate Modal from your Python environment:
   ```powershell
   python -m pip install modal
   python -m modal setup
   ```
2. Create a Modal secret with a Hugging Face token that has accepted access to [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) and [`facebook/dinov3-vitb16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m):
   ```powershell
   python -m modal secret create court-lab-secrets HF_TOKEN=hf_YOUR_TOKEN_HERE
   ```
3. Deploy the Modal app (`deploy/modal_worker.py`) and pre-download the model weights into the persistent Modal Volume (`court-lab-data`):
   ```powershell
   python -m modal deploy deploy/modal_worker.py
   python -m modal run deploy/modal_worker.py::warmup
   ```
   Copy the `web` endpoint URL printed by `modal deploy` (e.g. `https://<your-workspace>--court-lab-web.modal.run`).
4. *(Optional, recommended)* Sync your local 132 test videos, existing saved uploads (`runs/dashboard`), and `runs/my-v42-test` into the private Modal Volume so **all 132 clips play back**, **Saved uploads** appear immediately, and **Rerun test set** is enabled:
   ```powershell
   python deploy/sync_modal_volume.py
   ```

## 2. Deploy the Frontend & Gateway on Vercel (GitHub Auto-Deploy)

1. Push this repository to GitHub (the 124 licensed OpenSportsLab videos remain excluded by `.gitignore`).
2. In the [Vercel Dashboard](https://vercel.com/new), import your GitHub repository:
   - **Framework Preset:** `Other`
   - **Build Command:** leave empty (`vercel.json` sets `"buildCommand": null` and `"outputDirectory": "web"`)
   - **Environment Variables:** add:
     - `COURT_LAB_BACKEND_URL` = your Modal `web` URL from step 1 (no trailing slash)
3. Deploy. Every feature—**Held-out results**, **Test a new clip** (up to 200 MiB MP4 upload + live SAM 3D previews + Explainability Studio), **Saved uploads**, and **Rerun test set**—will work on your `*.vercel.app` URL.

## Optional Configuration

- **GPU tier:** Set `COURT_LAB_MODAL_GPU=T4` (or `L4`, default, or `A10G`) when deploying `modal_worker.py` to adjust cost vs speed.
- **Protect batch reruns on public links:** Set `COURT_LAB_DISABLE_BATCH=1` inside `court-lab-secrets` on Modal if you want visitors to upload individual clips without triggering full 132-clip test reruns.
- **Archive-only fallback:** If `COURT_LAB_BACKEND_URL` is omitted on Vercel, `api/proxy.js` still serves the bundled `artifacts/v4.2` 132-clip results, UMAP plots, contact pose images, and the 8 attributed videos.
