"""Modal cloud GPU backend for Court Lab (SAM 3D Body + DINOv3 + FastAPI)."""

from contextlib import contextmanager
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
from uuid import uuid4

import modal


APP_NAME = os.environ.get("COURT_LAB_MODAL_APP", "court-lab")
VOLUME_NAME = os.environ.get("COURT_LAB_MODAL_VOLUME", "court-lab-data")
GPU_TYPE = os.environ.get("COURT_LAB_MODAL_GPU", "L4")
SECRET_NAME = os.environ.get("COURT_LAB_MODAL_SECRET", "court-lab-secrets")

ROOT_DIR = Path(__file__).resolve().parents[1]
META_COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"
REMOTE_APP = "/app"
REMOTE_VOL = "/vol"

PUBLIC_TESTING_FILES = {
    "README.md",
    "sources.json",
    "test.jsonl",
    "videos/alcaraz-wu-2026.mp4",
    "videos/sabalenka-zheng-2024.mp4",
    "videos/davis-volley-error.mp4",
    "videos/davis-serve.mp4",
    "videos/ncaa-serve.mp4",
    "videos/ncaa-running-volley.mp4",
    "videos/ned-japan-overhead-error.mp4",
    "videos/ned-japan-forehand.mp4",
}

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
        "fastapi[standard]",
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
        "COURT_LAB_JOBS_DIR": f"{REMOTE_VOL}/jobs",
        "COURT_LAB_LOCAL_EVALUATION": f"{REMOTE_VOL}/my-v42-test",
        "COURT_LAB_VIDEOS_DIR": f"{REMOTE_VOL}/testing-videos",
        "COURT_LAB_BUNDLE": "runs/tennis-quality-v4.2-pilot300.joblib",
        "OPENBLAS_NUM_THREADS": "3",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(ROOT_DIR / "shot_prototype", remote_path=f"{REMOTE_APP}/shot_prototype")
    .add_local_dir(ROOT_DIR / "scripts", remote_path=f"{REMOTE_APP}/scripts")
    .add_local_dir(ROOT_DIR / "artifacts" / "v4.2", remote_path=f"{REMOTE_APP}/artifacts/v4.2")
    .add_local_dir(ROOT_DIR / "web", remote_path=f"{REMOTE_APP}/web")
    .add_local_file(
        ROOT_DIR / "runs" / "tennis-quality-v4.2-pilot300.joblib",
        remote_path=f"{REMOTE_APP}/runs/tennis-quality-v4.2-pilot300.joblib",
    )
    .add_local_file(
        ROOT_DIR / "data" / "testing" / "test.jsonl",
        remote_path=f"{REMOTE_APP}/data/testing/test.jsonl",
    )
    .add_local_file(
        ROOT_DIR / "data" / "testing" / "sources.json",
        remote_path=f"{REMOTE_APP}/data/testing/sources.json",
    )
    .add_local_file(
        Path(__file__).resolve(),
        remote_path=f"{REMOTE_APP}/deploy/modal_worker.py",
    )
)

for _public_file in sorted(f for f in PUBLIC_TESTING_FILES if f.startswith("videos/")):
    _candidate = ROOT_DIR / "data" / "testing" / _public_file
    if _candidate.is_file():
        image = image.add_local_file(_candidate, remote_path=f"{REMOTE_APP}/data/testing/{_public_file}")

app = modal.App(APP_NAME, image=image)


def _commit_volume():
    try:
        volume.commit()
    except Exception:
        pass


def _reload_volume():
    try:
        volume.reload()
    except Exception:
        pass


def _configure_runtime_paths():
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


class ModalPreview:
    """Dashboard Preview observer that commits live frame previews to the Modal Volume."""

    def __init__(self, directory, base_preview):
        self._base = base_preview(directory)
        self.directory = directory

    @property
    def current_index(self):
        return self._base.current_index

    def start_batch_clip(self, index):
        self._base.start_batch_clip(index)
        _commit_volume()

    def stage(self, stage, **values):
        self._base.stage(stage, **values)
        _commit_volume()

    def frame(self, count, total, sample, predictions, faces):
        self._base.frame(count, total, sample, predictions, faces)
        if count == 1 or count == total or count % 3 == 0:
            _commit_volume()

    def contact(self, analysis, faces):
        self._base.contact(analysis, faces)
        _commit_volume()


@app.cls(
    gpu=GPU_TYPE,
    timeout=1800,
    scaledown_window=120,
    max_containers=3,
    volumes={REMOTE_VOL: volume},
    secrets=[hf_secret],
)
class CourtLabGPU:
    @modal.enter()
    def load_models(self):
        _configure_runtime_paths()
        _reload_volume()
        from shot_prototype.space import ShotSpacePlacer

        bundle_path = Path(REMOTE_APP) / os.environ["COURT_LAB_BUNDLE"]
        self.bundle_path = bundle_path
        self.placer = ShotSpacePlacer(bundle_path)
        if self.placer.state["backend"] != "real":
            raise RuntimeError("Court Lab requires a real-video model bundle")
        # Warm SAM 3D Body, DINOv3, and SSDLite once when the GPU container boots.
        _ = self.placer.extractor.detector
        _ = self.placer.extractor.sam
        _ = self.placer.extractor.dino

    @modal.method()
    def warmup(self):
        _commit_volume()
        return {"ok": True, "gpu": GPU_TYPE}

    @modal.method()
    def run_placement(self, job_id: str):
        _configure_runtime_paths()
        _reload_volume()
        from scripts import dashboard_analysis, serve_dashboard
        from shot_prototype.artifacts import read_json, write_json

        folder = serve_dashboard.JOBS / job_id
        info = folder / "job.json"
        job = read_json(info)
        log_path = folder / "console.log"
        try:
            preview = ModalPreview(folder, dashboard_analysis.Preview)
            self.placer.extractor.analysis_observer = preview
            self.placer.extractor.collect_telemetry = True
            self.placer.extractor.last_telemetry = None
            log_path.write_text(f"Starting GPU placement for {job.get('name', job_id)} on {GPU_TYPE}\n", encoding="utf-8")
            _commit_volume()
            result = dashboard_analysis.place(self.placer, folder, promoted=True)
            # Re-attach ModalPreview if place() overwrote analysis_observer
            write_json(info, {**job, "status": "complete"})
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"Completed placement: {result.get('region', result.get('status'))}\n")
        except Exception as error:
            tb = traceback.format_exc()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(tb)
            write_json(info, {**job, "status": "failed", "error": str(error)})
        finally:
            self.placer.extractor.analysis_observer = None
            self.placer.extractor.last_telemetry = None
            _commit_volume()

    @modal.method()
    def run_batch(self, job_id: str):
        _configure_runtime_paths()
        _reload_volume()
        from dataclasses import replace
        from scripts import dashboard_analysis, serve_dashboard
        from shot_prototype.artifacts import read_json, write_json
        from shot_prototype.space import evaluate

        folder = serve_dashboard.JOBS / job_id
        info = folder / "job.json"
        job = read_json(info)
        log_path = folder / "console.log"
        clips = [replace(clip, path=serve_dashboard.clip_video_path(clip)) for clip in serve_dashboard.test_clips()]
        try:
            preview = ModalPreview(folder, dashboard_analysis.Preview)
            self.placer.extractor.analysis_observer = preview
            self.placer.extractor.collect_telemetry = True
            orig_score = self.placer.score

            def score_and_save(path, plot_path, include_promoted=False, hitter_roi=None):
                self.placer.extractor.last_telemetry = None
                result = orig_score(path, plot_path, include_promoted=include_promoted, hitter_roi=hitter_roi)
                idx = preview.current_index
                dashboard_analysis.save_telemetry(
                    self.placer,
                    result,
                    folder / "telemetry" / f"{idx:06}.json",
                    folder / "frames" / f"{idx:06}",
                    f"/api/jobs/{folder.name}/frames/{idx:06}",
                )
                _commit_volume()
                return result

            log_path.write_text(f"Starting batch evaluation ({len(clips)} clips) on {GPU_TYPE}\n", encoding="utf-8")
            _commit_volume()
            self.placer.score = score_and_save
            try:
                evaluate(self.placer, clips, folder, before_clip=preview.start_batch_clip)
            finally:
                self.placer.score = orig_score

            # Persist the fresh evaluation as the active saved archive on the volume.
            saved_dir = Path(os.environ["COURT_LAB_LOCAL_EVALUATION"])
            if saved_dir.exists():
                shutil.rmtree(saved_dir)
            shutil.copytree(folder, saved_dir)
            write_json(info, {**job, "status": "complete"})
            with log_path.open("a", encoding="utf-8") as log:
                log.write("Completed batch evaluation.\n")
        except Exception as error:
            tb = traceback.format_exc()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(tb)
            write_json(info, {**job, "status": "failed", "error": str(error)})
        finally:
            self.placer.extractor.analysis_observer = None
            self.placer.extractor.last_telemetry = None
            _commit_volume()

    @modal.method()
    def run_heldout_uploads(self, job_id: str):
        _configure_runtime_paths()
        _reload_volume()
        from dataclasses import replace
        from scripts import dashboard_analysis, serve_dashboard
        from shot_prototype.artifacts import read_json, write_json

        folder = serve_dashboard.JOBS / job_id
        info = folder / "job.json"
        job = read_json(info)
        log_path = folder / "console.log"
        manifest = Path(REMOTE_APP) / serve_dashboard.MANIFEST
        try:
            log_path.write_text(f"Starting held-out uploads on {GPU_TYPE}\n", encoding="utf-8")
            _commit_volume()
            # Monkey-patch read_manifest temporarily inside held_out if volume videos exist
            orig_read_manifest = dashboard_analysis.read_manifest

            def resolved_manifest(path):
                return [replace(clip, path=serve_dashboard.clip_video_path(clip)) for clip in orig_read_manifest(path)]

            dashboard_analysis.read_manifest = resolved_manifest
            try:
                dashboard_analysis.held_out(self.placer, self.bundle_path, manifest, folder)
            finally:
                dashboard_analysis.read_manifest = orig_read_manifest
            write_json(info, {**job, "status": "complete"})
        except Exception as error:
            tb = traceback.format_exc()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(tb)
            write_json(info, {**job, "status": "failed", "error": str(error)})
        finally:
            _commit_volume()


@app.function(
    timeout=300,
    scaledown_window=180,
    volumes={REMOTE_VOL: volume},
)
@modal.asgi_app()
def web():
    _configure_runtime_paths()
    _reload_volume()

    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from urllib.parse import unquote

    from scripts import serve_dashboard
    from shot_prototype.artifacts import digest_file, read_json, write_json

    api = FastAPI(title="Court Lab Cloud API")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    active_reads = 0

    @contextmanager
    def refresh_for_read():
        nonlocal active_reads
        if active_reads == 0:
            _reload_volume()
        active_reads += 1
        try:
            yield
        finally:
            active_reads -= 1

    def active_saved_dir():
        local_eval = Path(os.environ["COURT_LAB_LOCAL_EVALUATION"])
        if (local_eval / "evaluation.json").is_file():
            return local_eval
        return Path(REMOTE_APP) / "artifacts/v4.2"

    def current_evaluation(folder):
        report = read_json(folder / "evaluation.json")
        rows = []
        saved_dir = active_saved_dir()
        for index, (clip, row) in enumerate(zip(serve_dashboard.test_clips(), report["clips"], strict=True)):
            if clip.clip_id != row["clip_id"]:
                raise ValueError("Evaluation rows do not match the held-out manifest")
            pose = f"pose/{index:06}.jpg"
            telemetry = f"telemetry/{index:06}.json"
            pose_url = f"/media/{index}/pose" if folder == saved_dir else f"/api/jobs/{folder.name}/{pose}"
            telemetry_url = f"/media/{index}/telemetry" if folder == saved_dir else f"/api/jobs/{folder.name}/{telemetry}"
            rows.append({
                **serve_dashboard.public_row(row),
                "index": index,
                "video": f"/media/{index}/video" if serve_dashboard.clip_video_path(clip).is_file() else None,
                "pose": pose_url if (folder / pose).is_file() else None,
                "telemetry": telemetry_url if (folder / telemetry).is_file() else None,
            })
        return {
            "summary": report["summary"],
            "clips": rows,
            "test_manifest": "/downloads/test.jsonl" if serve_dashboard.MANIFEST == serve_dashboard.TEST_MANIFEST else None,
        }

    def file_response(path: Path, request: Request, content_type: str | None = None):
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        size = path.stat().st_size
        media_type = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = request.headers.get("range")
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Accept-Ranges": "bytes",
        }
        if range_header:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header.strip())
            if not match or int(match[1]) >= size:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
            start = int(match[1])
            requested_end = int(match[2]) if match[2] else min(size - 1, start + 4 * 1024 * 1024 - 1)
            end = min(requested_end, size - 1)
            if end < start:
                raise HTTPException(status_code=416, detail="Invalid media range.")
            with path.open("rb") as source:
                source.seek(start)
                chunk = source.read(end - start + 1)
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            headers["Content-Length"] = str(len(chunk))
            return Response(content=chunk, status_code=206, media_type=media_type, headers=headers)

        data = path.read_bytes()
        headers["Content-Length"] = str(len(data))
        return Response(content=data, status_code=200, media_type=media_type, headers=headers)

    @api.get("/health")
    def health():
        return {"ok": True, "mode": "modal-gpu", "gpu": GPU_TYPE}

    @api.get("/api/evaluation")
    def get_evaluation():
        with refresh_for_read():
            return JSONResponse(current_evaluation(active_saved_dir()), headers={"Cache-Control": "no-store"})

    @api.get("/downloads/test.jsonl")
    def download_manifest(request: Request):
        if serve_dashboard.MANIFEST != serve_dashboard.TEST_MANIFEST:
            raise HTTPException(status_code=404, detail="File not found.")
        return file_response(Path(REMOTE_APP) / serve_dashboard.MANIFEST, request, "application/x-ndjson")

    @api.get("/downloads/evaluation.json")
    def download_evaluation(request: Request):
        with refresh_for_read():
            return file_response(active_saved_dir() / "evaluation.json", request, "application/json")

    @api.get("/api/uploads")
    def get_uploads():
        with refresh_for_read():
            return JSONResponse(serve_dashboard.saved_uploads(), headers={"Cache-Control": "no-store"})

    @api.get("/api/held-out-uploads")
    def get_held_out_uploads():
        with refresh_for_read():
            pointer = serve_dashboard.JOBS / "held-out-job.json"
            data = read_json(pointer) if pointer.is_file() else {}
            return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @api.get("/media/map")
    def get_media_map(request: Request):
        with refresh_for_read():
            return file_response(active_saved_dir() / "held-out-embeddings.png", request)

    @api.get("/media/{index}/{asset}")
    def get_media_asset(index: int, asset: str, request: Request):
        with refresh_for_read():
            clips = serve_dashboard.test_clips()
            if not 0 <= index < len(clips):
                raise HTTPException(status_code=404, detail="Clip not found.")
            saved = active_saved_dir()
            video_path = serve_dashboard.clip_video_path(clips[index])
            if asset == "playback":
                copy = serve_dashboard.playback_copy(video_path)
                _commit_volume()
                return file_response(copy, request, "video/mp4")
            if asset == "telemetry":
                return file_response(saved / "telemetry" / f"{index:06}.json", request, "application/json")
            mapping = {
                "video": video_path,
                "pose": saved / "pose" / f"{index:06}.jpg",
                "plot": saved / "plots" / f"{index:06}.png",
            }
            if asset in mapping:
                return file_response(mapping[asset], request)
            raise HTTPException(status_code=404, detail="File not found.")

    @api.get("/media/{index}/frames/{filename}")
    def get_media_frame(index: int, filename: str, request: Request):
        if not re.fullmatch(r"[0-9]{2,6}\.jpg", filename):
            raise HTTPException(status_code=404, detail="File not found.")
        with refresh_for_read():
            return file_response(active_saved_dir() / "frames" / f"{index:06}" / filename, request)

    @api.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        if not serve_dashboard.JOB_ID.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        with refresh_for_read():
            folder = serve_dashboard.JOBS / job_id
            info = folder / "job.json"
            if not info.is_file():
                raise HTTPException(status_code=404, detail="Job not found.")
            status = read_json(info)
            progress = folder / "progress.json"
            if progress.is_file():
                status["progress"] = read_json(progress)
            analysis = folder / "analysis.json"
            if analysis.is_file():
                status["analysis"] = read_json(analysis)
            if status["status"] == "complete":
                if status["kind"] == "heldout_uploads":
                    status["result"] = read_json(folder / "held-out.json")
                elif status["kind"] == "batch":
                    status["result"] = current_evaluation(folder)
                else:
                    status["result"] = serve_dashboard.public_row(read_json(folder / "placement.json"))
                    if (folder / "telemetry.json").is_file():
                        status["telemetry"] = f"/api/jobs/{job_id}/telemetry.json"
            return JSONResponse(status, headers={"Cache-Control": "no-store"})

    @api.get("/api/jobs/{job_id}/{asset}")
    def get_job_asset(job_id: str, asset: str, request: Request):
        if not serve_dashboard.JOB_ID.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        with refresh_for_read():
            folder = serve_dashboard.JOBS / job_id
            if asset == "playback":
                copy = serve_dashboard.playback_copy(folder / "input.mp4")
                _commit_volume()
                return file_response(copy, request, "video/mp4")
            if asset == "console.log":
                return file_response(folder / "console.log", request, "text/plain; charset=utf-8")
            if asset == "telemetry.json":
                return file_response(folder / "telemetry.json", request, "application/json")
            if asset in {"evaluation.json", "placement.png", "input.mp4", "live.jpg", "contact.jpg"}:
                return file_response(folder / asset, request)
            raise HTTPException(status_code=404, detail="File not found.")

    @api.get("/api/jobs/{job_id}/{kind}/{filename}")
    def get_job_nested_asset(job_id: str, kind: str, filename: str, request: Request):
        if not serve_dashboard.JOB_ID.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        with refresh_for_read():
            folder = serve_dashboard.JOBS / job_id
            if kind == "telemetry" and re.fullmatch(r"[0-9]{6}\.json", filename):
                return file_response(folder / "telemetry" / filename, request, "application/json")
            if kind == "frames" and re.fullmatch(r"[0-9]{2,6}\.jpg", filename):
                return file_response(folder / "frames" / filename, request)
            if kind == "plots" and re.fullmatch(r"[0-9]{6}\.png", filename):
                return file_response(folder / "plots" / filename, request)
            if kind == "pose" and re.fullmatch(r"[0-9]{6}\.jpg", filename):
                return file_response(folder / "pose" / filename, request)
            raise HTTPException(status_code=404, detail="File not found.")

    @api.get("/api/jobs/{job_id}/frames/{clip_dir}/{filename}")
    def get_job_batch_frame(job_id: str, clip_dir: str, filename: str, request: Request):
        if (
            not serve_dashboard.JOB_ID.fullmatch(job_id)
            or not re.fullmatch(r"[0-9]{6}", clip_dir)
            or not re.fullmatch(r"[0-9]{2,6}\.jpg", filename)
        ):
            raise HTTPException(status_code=404, detail="File not found.")
        with refresh_for_read():
            return file_response(serve_dashboard.JOBS / job_id / "frames" / clip_dir / filename, request)

    @api.post("/api/place")
    async def post_place(request: Request):
        if request.headers.get("x-dashboard-request") != "1":
            raise HTTPException(status_code=403, detail="Use the dashboard to submit jobs.")
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "video/mp4":
            raise HTTPException(status_code=400, detail="Choose an MP4 video under 200 MB.")
        body = await request.body()
        if not 0 < len(body) <= serve_dashboard.MAX_VIDEO_BYTES:
            raise HTTPException(status_code=400, detail="Choose an MP4 video under 200 MB.")

        job_id = uuid4().hex
        folder = serve_dashboard.JOBS / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "input.mp4").write_bytes(body)
        bundle_digest = digest_file(Path(REMOTE_APP) / serve_dashboard.BUNDLE)
        name = unquote(request.headers.get("x-clip-name", ""))[:180] or "Uploaded clip"
        job = {"kind": "placement", "status": "running", "bundle_sha256": bundle_digest, "name": name}
        write_json(folder / "job.json", job)
        write_json(folder / "analysis.json", {"stage": "Queued on Cloud GPU worker…"})
        _commit_volume()
        CourtLabGPU().run_placement.spawn(job_id)
        return JSONResponse({"id": job_id}, status_code=202)

    @api.post("/api/batch")
    def post_batch(request: Request):
        if request.headers.get("x-dashboard-request") != "1":
            raise HTTPException(status_code=403, detail="Use the dashboard to submit jobs.")
        if os.environ.get("COURT_LAB_DISABLE_BATCH") == "1":
            raise HTTPException(status_code=403, detail="Public batch reruns are disabled by the owner.")
        with refresh_for_read():
            missing = sum(not serve_dashboard.clip_video_path(clip).is_file() for clip in serve_dashboard.test_clips())
        if missing:
            return JSONResponse(
                {"error": f"Restore the {missing} missing test videos before rerunning the full set.", "missing_videos": missing},
                status_code=409,
            )
        job_id = uuid4().hex
        folder = serve_dashboard.JOBS / job_id
        folder.mkdir(parents=True, exist_ok=True)
        bundle_digest = digest_file(Path(REMOTE_APP) / serve_dashboard.BUNDLE)
        job = {"kind": "batch", "status": "running", "bundle_sha256": bundle_digest}
        write_json(folder / "job.json", job)
        write_json(folder / "analysis.json", {"stage": "Queued full test set on Cloud GPU…"})
        _commit_volume()
        CourtLabGPU().run_batch.spawn(job_id)
        return JSONResponse({"id": job_id}, status_code=202)

    @api.post("/api/held-out-uploads")
    def post_heldout_uploads(request: Request):
        if request.headers.get("x-dashboard-request") != "1":
            raise HTTPException(status_code=403, detail="Use the dashboard to submit jobs.")
        with refresh_for_read():
            missing = sum(not serve_dashboard.clip_video_path(clip).is_file() for clip in serve_dashboard.test_clips())
        if missing:
            return JSONResponse(
                {"error": f"Restore the {missing} missing test videos before rerunning the full set.", "missing_videos": missing},
                status_code=409,
            )
        job_id = uuid4().hex
        folder = serve_dashboard.JOBS / job_id
        folder.mkdir(parents=True, exist_ok=True)
        bundle_digest = digest_file(Path(REMOTE_APP) / serve_dashboard.BUNDLE)
        job = {"kind": "heldout_uploads", "status": "running", "bundle_sha256": bundle_digest}
        write_json(folder / "job.json", job)
        write_json(serve_dashboard.JOBS / "held-out-job.json", {"id": job_id})
        _commit_volume()
        CourtLabGPU().run_heldout_uploads.spawn(job_id)
        return JSONResponse({"id": job_id}, status_code=202)

    return api


@app.local_entrypoint()
def warmup():
    """Pre-download SAM 3D Body, DINOv3, and SSDLite weights into the Modal Volume."""
    print(CourtLabGPU().warmup.remote())
