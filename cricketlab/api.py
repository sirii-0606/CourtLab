"""FastAPI server for PitchLab synchronized video analysis, inference jobs, and coach reviews."""

from __future__ import annotations

import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock, Thread
import traceback
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .annotation import (
    _normalize_technique_score,
    compute_dataset_agreement,
    compute_pilot_report,
    list_action_audits,
    load_annotation_queue,
    load_rubric,
    record_coach_review,
    redact_action_for_blind_review,
    save_action_annotation,
)
from .batting import compare_history
from .inference import CricketPredictor
from .video_analysis import analyze_video_clip
from .ingest import ingest_action
from .schemas import ActionRecord, CONTACT_CLASSES, ReviewStatus, SHOT_TYPES
from .storage import atomic_write, digest_file, read_actions, read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
MAX_VIDEO_BYTES = 200 * 1024**2
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


class CoachReviewPayload(BaseModel):
    reviewer_id: str = Field(default="coach_01", min_length=1)
    technique_overall: int | str | None = None
    contact_class: str | None = None
    shot_type: str | None = None
    rationale: str = ""


class AnnotationUpdatePayload(BaseModel):
    reviewer_id: str = Field(default="coach_01", min_length=1)
    review_status: str = Field(default="approved")
    blind_mode: bool = Field(default=False)
    events: dict[str, Any] | None = None
    delivery: dict[str, Any] | None = None
    labels: dict[str, Any] | None = None
    technique_overall: int | str | None = None
    technique_attributes: dict[str, int | str] | None = None
    rationale: str | None = None
    contact_class: str | None = None
    contact_interval_ms: list[float] | None = None
    shot_type: str | None = None
    outcome_class: str | None = None
    contact_ms: float | None = None
    offset_ms: float | None = None
    notes: str | None = None


def _playback_copy(source: Path, cache_dir: Path, lock: Lock) -> Path:
    """Encode browser-ready H.264 MP4 preview once per source SHA-256 while retaining raw bytes."""
    digest = digest_file(source)
    output = cache_dir / f"{digest}.mp4"
    if output.is_file():
        return output
    cache_dir.mkdir(parents=True, exist_ok=True)
    with lock:
        if not output.is_file():
            try:
                from imageio_ffmpeg import get_ffmpeg_exe

                def _encode(temp: Path) -> None:
                    subprocess.run(
                        [
                            get_ffmpeg_exe(),
                            "-nostdin",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(source),
                            "-map",
                            "0:v:0",
                            "-map",
                            "0:a:0?",
                            "-vf",
                            "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-preset",
                            "veryfast",
                            "-threads",
                            "2",
                            "-c:a",
                            "aac",
                            "-movflags",
                            "+faststart",
                            str(temp),
                        ],
                        check=True,
                    )

                atomic_write(output, _encode)
            except Exception:
                # Fallback to original MP4 if ffmpeg transcoding is unavailable
                return source
    return output


def _file_response(path: Path, request: Request, content_type: str | None = None) -> Response:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    size = path.stat().st_size
    media_type = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    range_header = request.headers.get("range")
    headers = {"X-Content-Type-Options": "nosniff", "Accept-Ranges": "bytes"}

    if range_header:
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header.strip())
        if not match or int(match[1]) >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        start = int(match[1])
        req_end = int(match[2]) if match[2] else min(size - 1, start + 4 * 1024 * 1024 - 1)
        end = min(req_end, size - 1)
        if end < start:
            raise HTTPException(status_code=416, detail="Invalid media range.")
        with path.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read(end - start + 1)
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(len(chunk))
        return Response(content=chunk, status_code=206, media_type=media_type, headers=headers)

    data = path.read_bytes()
    headers["Content-Length"] = str(len(data))
    return Response(content=data, status_code=200, media_type=media_type, headers=headers)


def create_app(
    *,
    artifacts_dir: str | Path | None = None,
    jobs_dir: str | Path | None = None,
    bundle_path: str | Path | None = None,
    annotation_manifest: str | Path | None = None,
) -> FastAPI:
    saved_dir = Path(
        artifacts_dir or os.environ.get("PITCHLAB_ARTIFACTS_DIR") or os.environ.get("CRICKETLAB_ARTIFACTS_DIR") or (ROOT / "artifacts/cricket-pilot")
    ).resolve()
    jobs_root = Path(
        jobs_dir or os.environ.get("PITCHLAB_JOBS_DIR") or os.environ.get("CRICKETLAB_JOBS_DIR") or (ROOT / "runs/cricket-jobs")
    ).resolve()
    jobs_root.mkdir(parents=True, exist_ok=True)
    playback_dir = jobs_root / "playback"
    audits_path = jobs_root / "review_audit.jsonl"

    resolved_bundle = (
        Path(bundle_path).resolve()
        if bundle_path is not None
        else Path(
            os.environ.get("PITCHLAB_BUNDLE")
            or os.environ.get("CRICKETLAB_BUNDLE")
            or (saved_dir / "cricketlab-pilot.joblib")
        ).resolve()
    )

    env_manifest = (
        os.environ.get("PITCHLAB_ANNOTATION_MANIFEST")
        or os.environ.get("CRICKETLAB_ANNOTATION_MANIFEST")
        or ""
    ).strip()

    def _find_saved_manifest(kind: str = "test") -> Path | None:
        direct = saved_dir / "dataset" / "manifests" / "test.jsonl"
        if direct.is_file():
            return direct
        eval_file = saved_dir / "evaluation.json"
        if not eval_file.is_file():
            return None
        try:
            report = read_json(eval_file)
            eval_ids = {str(a.get("action_id")) for a in report.get("actions", []) if a.get("action_id")}
        except Exception:
            eval_ids = set()
        if not eval_ids:
            return None
        candidates = (
            sorted((ROOT / "data").glob("*/manifests/annotated_draft.jsonl"))
            + sorted((ROOT / "data").glob("*/manifests/reviewed.jsonl"))
            + sorted((ROOT / "data").glob("*/splits/test.jsonl"))
            if kind == "annotation"
            else sorted((ROOT / "data").glob("*/splits/test.jsonl"))
        )
        for cand in candidates:
            try:
                cand_ids = {a.action_id for a in read_actions(cand)}
            except Exception:
                continue
            if eval_ids.issubset(cand_ids):
                return cand.resolve()
        return None

    default_manifest = (
        Path(annotation_manifest).resolve()
        if annotation_manifest is not None
        else Path(env_manifest).resolve()
        if env_manifest
        else (_find_saved_manifest("annotation") or (saved_dir / "dataset" / "manifests" / "test.jsonl")).resolve()
    )
    allowed_manifest_roots = tuple(
        dict.fromkeys([ROOT.resolve(), saved_dir, jobs_root, default_manifest.parent.resolve()])
    )

    api = FastAPI(title="PitchLab Pre-Contact Batting Analytics API", version="1.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    infer_lock = Lock()
    playback_lock = Lock()
    annotation_lock = Lock()
    predictor_cache: dict[str, CricketPredictor] = {}

    def _resolve_manifest_path(manifest_param: str | None = None) -> Path:
        if manifest_param is None or not manifest_param.strip():
            if not default_manifest.is_file():
                raise HTTPException(
                    status_code=404,
                    detail=f"Annotation manifest not found at {default_manifest}. Import clips or run `python -m cricketlab demo-setup` first.",
                )
            return default_manifest

        raw = manifest_param.strip()
        if "\x00" in raw or ".." in Path(raw).parts:
            raise HTTPException(status_code=400, detail="Invalid manifest path.")

        raw_path = Path(raw)
        candidate = raw_path.resolve() if raw_path.is_absolute() else (ROOT / raw_path).resolve()
        if candidate.suffix.lower() != ".jsonl":
            raise HTTPException(status_code=400, detail="Annotation manifest must be a .jsonl file.")
        if not any(candidate.is_relative_to(root) for root in allowed_manifest_roots):
            raise HTTPException(status_code=400, detail="Manifest path must stay within the workspace.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Annotation manifest not found.")
        return candidate

    def _display_manifest_path(manifest_path: Path) -> str:
        resolved = manifest_path.resolve()
        if resolved.is_relative_to(ROOT.resolve()):
            return resolved.relative_to(ROOT.resolve()).as_posix()
        return resolved.name

    def _load_manifest_actions(manifest_path: Path) -> dict[str, ActionRecord]:
        text = manifest_path.read_text(encoding="utf-8-sig").strip()
        if not text:
            return {}
        return {a.action_id: a for a in read_actions(manifest_path)}

    VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi")

    def _resolve_annotation_video(action: ActionRecord, view: str, manifest_path: Path) -> Path | None:
        asset = action.cameras.get(view)
        if asset is None or "\x00" in asset.path:
            return None
        raw_path = Path(asset.path)
        manifest_dir = manifest_path.parent.resolve()
        allowed_roots = list(allowed_manifest_roots) + [manifest_dir]
        if manifest_dir.name in ("manifests", "splits"):
            allowed_roots.append(manifest_dir.parent.resolve())
        allowed_video_roots = tuple(dict.fromkeys(allowed_roots))

        def _is_allowed_video(path: Path) -> bool:
            return (
                path.suffix.lower() in VIDEO_EXTENSIONS
                and path.is_file()
                and any(path.is_relative_to(root) for root in allowed_video_roots)
            )

        if raw_path.is_absolute():
            resolved = raw_path.resolve()
            return resolved if _is_allowed_video(resolved) else None

        candidate_bases = [
            manifest_dir,
            manifest_dir.parent.resolve(),
            (saved_dir / "dataset").resolve(),
            saved_dir.resolve(),
            ROOT.resolve(),
        ]
        for base in dict.fromkeys(candidate_bases):
            resolved = (base / raw_path).resolve()
            if _is_allowed_video(resolved):
                return resolved
        return None

    def _get_predictor() -> CricketPredictor:
        key = str(resolved_bundle)
        if key not in predictor_cache:
            if not resolved_bundle.is_file():
                raise FileNotFoundError(
                    f"Model bundle not found at {resolved_bundle}. Run `python -m cricketlab demo-setup` or train a bundle first."
                )
            predictor_cache[key] = CricketPredictor(resolved_bundle)
        return predictor_cache[key]

    def _saved_test_manifest_and_actions() -> tuple[Path | None, dict[str, Any]]:
        manifest = _find_saved_manifest("test")
        if manifest is None or not manifest.is_file():
            return None, {}
        return manifest, {a.action_id: a for a in read_actions(manifest)}

    def _list_jobs() -> list[dict[str, Any]]:
        rows = []
        for job_file in jobs_root.glob("*/job.json"):
            if not JOB_ID_RE.fullmatch(job_file.parent.name):
                continue
            try:
                job = read_json(job_file)
                if job.get("status") == "complete" and (job_file.parent / "prediction.json").is_file():
                    pred = read_json(job_file.parent / "prediction.json")
                    job["shot_verdict"] = pred.get("shot_verdict")
                    job["shot_result"] = pred.get("shot_result")
                    job["player_forecast"] = pred.get("player_forecast")
                    job["good_vs_bad_score"] = pred.get("good_vs_bad_score")
                    job["contact_top"] = (
                        max(pred["contact"].items(), key=lambda kv: kv[1])[0] if pred.get("contact") else None
                    )
                rows.append((job_file.stat().st_mtime_ns, {**job, "id": job_file.parent.name}))
            except Exception:
                continue
        return [item for _, item in sorted(rows, key=lambda pair: pair[0], reverse=True)]

    def _find_job_video(job_folder: Path, view: str) -> Path | None:
        for ext in VIDEO_EXTENSIONS:
            candidate = job_folder / f"{view}{ext}"
            if candidate.is_file():
                return candidate
        return None

    def _run_analysis_job(job_folder: Path, job_meta: dict[str, Any]) -> None:
        info_path = job_folder / "job.json"
        log_path = job_folder / "console.log"
        try:
            write_json(job_folder / "progress.json", {"stage": "Loading PitchLab causal model…", "percent": 15})
            predictor = _get_predictor()
            write_json(
                job_folder / "progress.json",
                {"stage": "Detecting batsman pose, bat path & impact, then scoring pre-contact…", "percent": 45},
            )
            analysis = analyze_video_clip(
                predictor,
                action_id=job_meta["action_id"],
                front_video=_find_job_video(job_folder, "front"),
                side_video=_find_job_video(job_folder, "side"),
                player_id=job_meta.get("player_id", "P_UPLOAD"),
                handedness=job_meta.get("handedness", "right"),
                offset_ms=float(job_meta.get("offset_ms", 0.0)),
                uncertainty_ms=float(job_meta.get("uncertainty_ms", 4.0)),
                shot_type=job_meta.get("shot_type", "other"),
                contact_ms=job_meta.get("contact_ms"),
                frames_output_dir=job_folder / "frames",
                frames_url_prefix=f"/api/jobs/{job_folder.name}/frames",
                plot_path=job_folder / "placement.png",
            )
            if analysis.get("telemetry") and analysis["prediction"]["status"] == "prediction_available":
                analysis["telemetry"]["player_comparison"] = compare_history(
                    jobs_root, job_meta, analysis["telemetry"]
                )
            write_json(job_folder / "prediction.json", analysis["prediction"])
            write_json(job_folder / "telemetry.json", analysis["telemetry"])
            write_json(job_folder / "analysis.json", analysis)
            write_json(job_folder / "progress.json", {"stage": "Complete", "percent": 100})
            log_path.write_text(
                f"Completed pre-contact analysis for {analysis['action_id']}: {analysis['prediction']['shot_verdict']}\n",
                encoding="utf-8",
            )
            write_json(
                info_path,
                {
                    **job_meta,
                    "status": "complete",
                    "contact_ms": analysis["contact_ms"],
                    "contact_source": analysis["contact_source"],
                },
            )
        except Exception as error:
            log_path.write_text(traceback.format_exc(), encoding="utf-8")
            write_json(info_path, {**job_meta, "status": "failed", "error": str(error)})
        finally:
            infer_lock.release()

    @api.get("/")
    def serve_index(request: Request):
        return _file_response(WEB_DIR / "index.html", request, "text/html; charset=utf-8")

    @api.get("/app.js")
    def serve_js(request: Request):
        return _file_response(WEB_DIR / "app.js", request, "application/javascript; charset=utf-8")

    @api.get("/styles.css")
    def serve_css(request: Request):
        return _file_response(WEB_DIR / "styles.css", request, "text/css; charset=utf-8")

    @api.get("/api/health")
    def health():
        return {
            "ok": True,
            "product": "PitchLab",
            "bundle_ready": resolved_bundle.is_file(),
            "artifacts_ready": (saved_dir / "evaluation.json").is_file(),
        }

    @api.get("/drive.png")
    def cover_image(request: Request):
        return _file_response(WEB_DIR / "drive.png", request, "image/png")

    # Only the explicitly prepared example is public. Never select a user's upload.
    example = Path(
        os.environ.get("PITCHLAB_EXAMPLE_DIR")
        or os.environ.get("CRICKETLAB_EXAMPLE_DIR")
        or (ROOT / "runs" / "dino-example")
    ).resolve()

    @api.get("/api/example")
    def example_analysis(request: Request):
        return _file_response(example / "telemetry.json", request, "application/json")

    @api.get("/api/example/{view}/{filename}")
    def example_frame(view: str, filename: str, request: Request):
        if view not in ("front", "side") or not re.fullmatch(r"[0-9]+[.]jpg", filename):
            raise HTTPException(status_code=404, detail="Unknown frame")
        return _file_response(example / "frames" / view / filename, request, "image/jpeg")

    default_reviewer_id = (
        os.environ.get("PITCHLAB_DEFAULT_REVIEWER_ID")
        or os.environ.get("CRICKETLAB_DEFAULT_REVIEWER_ID")
        or ""
    ).strip() or None

    @api.get("/api/runtime")
    def runtime_info():
        return JSONResponse(
            {
                "mode": "local",
                "product": "PitchLab",
                "artifactsDir": saved_dir.name,
                "bundleName": resolved_bundle.name,
                "exampleReady": (example / "telemetry.json").is_file(),
                "backendUrl": None,
                "maxUploadBytes": MAX_VIDEO_BYTES,
                "bundle_ready": resolved_bundle.is_file(),
                "defaultReviewerId": default_reviewer_id,
                "rubric": load_rubric(),
            },
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/api/evaluation")
    def get_evaluation():
        eval_file = saved_dir / "evaluation.json"
        if not eval_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="No saved evaluation found. Run `python -m cricketlab demo-setup` first.",
            )
        report = read_json(eval_file)
        abl_file = saved_dir / "ablations.json"
        if abl_file.is_file():
            report["ablations"] = read_json(abl_file)
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    @api.get("/api/ablations")
    def get_ablations():
        abl_file = saved_dir / "ablations.json"
        if not abl_file.is_file():
            raise HTTPException(status_code=404, detail="No ablation report found.")
        return JSONResponse(read_json(abl_file), headers={"Cache-Control": "no-store"})

    @api.get("/api/uploads")
    def get_uploads():
        return JSONResponse(_list_jobs(), headers={"Cache-Control": "no-store"})

    @api.post("/api/analyze", status_code=202)
    async def post_analyze(
        front_video: UploadFile | None = File(default=None),
        side_video: UploadFile | None = File(default=None),
        action_name: str = Form(default="Uploaded batting clip"),
        player_id: str = Form(default="P_UPLOAD"),
        handedness: str = Form(default="right"),
        shot_type: str = Form(default="other"),
        offset_ms: float = Form(default=0.0),
        uncertainty_ms: float = Form(default=4.0),
        contact_ms: str = Form(default=""),
    ):
        if front_video is None and side_video is None:
            raise HTTPException(status_code=400, detail="Upload at least one MP4 video (front and/or side view).")
        if not math.isfinite(offset_ms):
            raise HTTPException(status_code=400, detail="offset_ms must be a finite number.")
        if not math.isfinite(uncertainty_ms) or uncertainty_ms < 0:
            raise HTTPException(status_code=400, detail="uncertainty_ms must be a finite number >= 0.")
        if shot_type not in SHOT_TYPES:
            raise HTTPException(status_code=400, detail=f"Invalid shot_type {shot_type!r}; expected one of {SHOT_TYPES}.")
        parsed_contact: float | None = None
        if contact_ms.strip():
            try:
                parsed_contact = float(contact_ms)
            except ValueError as error:
                raise HTTPException(
                    status_code=400,
                    detail="contact_ms must be a positive finite number in milliseconds.",
                ) from error
            if not math.isfinite(parsed_contact) or parsed_contact <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="contact_ms must be a positive finite number in milliseconds.",
                )
        if not infer_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Another video analysis job is currently running.")

        started = False
        job_folder: Path | None = None
        try:
            job_id = uuid4().hex
            job_folder = jobs_root / job_id
            job_folder.mkdir(parents=True, exist_ok=True)
            has_front = False
            has_side = False

            for field_name, upload in (("front", front_video), ("side", side_video)):
                if upload is None:
                    continue
                raw = await upload.read()
                if not 0 < len(raw) <= MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=400, detail=f"{field_name} video must be a nonempty video <= 200 MiB.")
                raw_ext = Path(upload.filename or "clip.mp4").suffix.lower()
                ext = raw_ext if raw_ext in VIDEO_EXTENSIONS else ".mp4"
                (job_folder / f"{field_name}{ext}").write_bytes(raw)
                if field_name == "front":
                    has_front = True
                else:
                    has_side = True

            action_id = f"BAT_UP_{job_id[:8].upper()}"
            job_meta = {
                "id": job_id,
                "action_id": action_id,
                "name": action_name.strip()[:160] or "Uploaded batting clip",
                "player_id": player_id.strip()[:40] or "P_UPLOAD",
                "handedness": handedness if handedness in ("right", "left", "unknown") else "right",
                "shot_type": shot_type,
                "offset_ms": float(offset_ms),
                "uncertainty_ms": float(uncertainty_ms),
                "contact_ms": parsed_contact,
                "video_hashes": [digest_file(path) for path in job_folder.iterdir() if path.suffix in VIDEO_EXTENSIONS],
                "has_front": has_front,
                "has_side": has_side,
                "status": "running",
            }
            write_json(job_folder / "job.json", job_meta)
            write_json(job_folder / "progress.json", {"stage": "Queued for causal analysis…", "percent": 5})
            Thread(target=_run_analysis_job, args=(job_folder, job_meta), daemon=True).start()
            started = True
            return JSONResponse({"id": job_id, "action_id": action_id}, status_code=202)
        finally:
            if not started:
                if job_folder is not None:
                    shutil.rmtree(job_folder, ignore_errors=True)
                infer_lock.release()

    @api.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        folder = jobs_root / job_id
        info = folder / "job.json"
        if not info.is_file():
            raise HTTPException(status_code=404, detail="Job not found.")
        payload = read_json(info)
        if (folder / "progress.json").is_file():
            payload["progress"] = read_json(folder / "progress.json")
        if payload.get("status") == "complete":
            if (folder / "prediction.json").is_file():
                payload["prediction"] = read_json(folder / "prediction.json")
            if (folder / "telemetry.json").is_file():
                payload["telemetry_url"] = f"/api/jobs/{job_id}/telemetry"
            if (folder / "placement.png").is_file():
                payload["plot_url"] = f"/api/jobs/{job_id}/plot"
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @api.get("/api/jobs/{job_id}/telemetry")
    def get_job_telemetry(job_id: str, request: Request):
        if not JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        return _file_response(jobs_root / job_id / "telemetry.json", request, "application/json")

    @api.get("/api/jobs/{job_id}/plot")
    def get_job_plot(job_id: str, request: Request):
        if not JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        return _file_response(jobs_root / job_id / "placement.png", request, "image/png")

    @api.get("/api/jobs/{job_id}/console.log")
    def get_job_log(job_id: str, request: Request):
        if not JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        return _file_response(jobs_root / job_id / "console.log", request, "text/plain; charset=utf-8")

    @api.get("/api/jobs/{job_id}/playback/{view}")
    def get_job_playback(job_id: str, view: str, request: Request):
        if not JOB_ID_RE.fullmatch(job_id) or view not in ("front", "side"):
            raise HTTPException(status_code=404, detail="Video not found.")
        src = _find_job_video(jobs_root / job_id, view)
        if src is None or not src.is_file():
            raise HTTPException(status_code=404, detail=f"{view} video not present for this job.")
        preview = _playback_copy(src, playback_dir, playback_lock)
        return _file_response(preview, request, "video/mp4")

    @api.get("/api/jobs/{job_id}/frames/{view}/{filename}")
    def get_job_frame(job_id: str, view: str, filename: str, request: Request):
        if not JOB_ID_RE.fullmatch(job_id) or view not in ("front", "side") or not SAFE_NAME_RE.fullmatch(filename):
            raise HTTPException(status_code=404, detail="Frame not found.")
        return _file_response(jobs_root / job_id / "frames" / view / filename, request, "image/jpeg")

    @api.get("/media/actions/{action_id}/telemetry")
    def get_action_telemetry(action_id: str, request: Request):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=404, detail="Action not found.")
        return _file_response(saved_dir / "telemetry" / f"{action_id}.json", request, "application/json")

    @api.get("/media/actions/{action_id}/plot")
    def get_action_plot(action_id: str, request: Request):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=404, detail="Action not found.")
        eval_file = saved_dir / "evaluation.json"
        if not eval_file.is_file():
            raise HTTPException(status_code=404, detail="Plot not found.")
        report = read_json(eval_file)
        row = next((a for a in report.get("actions", []) if a["action_id"] == action_id), None)
        if row is None:
            raise HTTPException(status_code=404, detail="Action not found.")
        return _file_response(saved_dir / "plots" / f"{row['index']:06d}.png", request, "image/png")

    @api.get("/media/actions/{action_id}/frames/{view}/{filename}")
    def get_action_frame(action_id: str, view: str, filename: str, request: Request):
        if not SAFE_NAME_RE.fullmatch(action_id) or view not in ("front", "side") or not SAFE_NAME_RE.fullmatch(filename):
            raise HTTPException(status_code=404, detail="Frame not found.")
        return _file_response(saved_dir / "frames" / action_id / view / filename, request, "image/jpeg")

    @api.get("/media/actions/{action_id}/playback/{view}")
    def get_action_playback(action_id: str, view: str, request: Request):
        if not SAFE_NAME_RE.fullmatch(action_id) or view not in ("front", "side"):
            raise HTTPException(status_code=404, detail="Video not found.")
        manifest_path, actions = _saved_test_manifest_and_actions()
        action = actions.get(action_id)
        if action is None or manifest_path is None:
            raise HTTPException(status_code=404, detail="Action not found.")
        video_path = _resolve_annotation_video(action, view, manifest_path)
        if video_path is None or not video_path.is_file():
            raise HTTPException(status_code=404, detail=f"{view} video unavailable.")
        preview = _playback_copy(video_path, playback_dir, playback_lock)
        return _file_response(preview, request, "video/mp4")

    @api.post("/api/actions/{action_id}/review")
    def post_action_review(action_id: str, payload: CoachReviewPayload):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=400, detail="Invalid action ID.")
        updates: dict[str, Any] = {}
        if payload.technique_overall is not None:
            try:
                updates["technique_overall"] = _normalize_technique_score(payload.technique_overall)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        if payload.contact_class is not None:
            if payload.contact_class not in (*CONTACT_CLASSES, "unknown"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid contact_class {payload.contact_class!r}; expected one of {(*CONTACT_CLASSES, 'unknown')}.",
                )
            updates["contact_class"] = payload.contact_class
        if payload.shot_type is not None:
            if payload.shot_type not in SHOT_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid shot_type {payload.shot_type!r}; expected one of {SHOT_TYPES}.",
                )
            updates["shot_type"] = payload.shot_type
        entry = record_coach_review(
            audits_path,
            action_id=action_id,
            reviewer_id=payload.reviewer_id,
            updated_labels=updates,
            rationale=payload.rationale,
            status=ReviewStatus.APPROVED,
        )
        return JSONResponse(entry.model_dump(mode="json"), status_code=201)

    @api.get("/api/actions/{action_id}/reviews")
    def get_action_reviews(action_id: str):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=400, detail="Invalid action ID.")
        audits = list_action_audits(audits_path, action_id=action_id)
        return JSONResponse([a.model_dump(mode="json") for a in audits], headers={"Cache-Control": "no-store"})

    @api.get("/api/annotation/queue")
    def get_annotation_queue(manifest: str | None = None, status: str | None = None):
        manifest_path = _resolve_manifest_path(manifest)
        queue = load_annotation_queue(manifest_path)
        items = queue["items"]
        if status:
            norm_status = status.strip().lower()
            if norm_status == "unreviewed":
                items = [row for row in items if row["unreviewed"]]
            elif norm_status == "approved":
                items = [row for row in items if row["review_status"] in ("approved", "adjudicated")]
            elif norm_status != "all":
                items = [row for row in items if row["review_status"] == norm_status]
        return JSONResponse(
            {
                "manifest_path": _display_manifest_path(manifest_path),
                "counts": queue["counts"],
                "items": items,
            },
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/api/annotation/action/{action_id}")
    def get_annotation_action(action_id: str, manifest: str | None = None, blind: bool = False):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=400, detail="Invalid action ID.")
        manifest_path = _resolve_manifest_path(manifest)
        actions = _load_manifest_actions(manifest_path)
        action = actions.get(action_id)
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found.")
        query = f"?manifest={quote(manifest.strip(), safe='/')}" if manifest and manifest.strip() else ""
        playback = {
            "front": f"/api/annotation/playback/{action_id}/front{query}" if "front" in action.cameras else None,
            "side": f"/api/annotation/playback/{action_id}/side{query}" if "side" in action.cameras else None,
        }
        audits = [] if blind else list_action_audits(audits_path, action_id=action_id)
        action_payload = redact_action_for_blind_review(action) if blind else action.model_dump(mode="json")
        return JSONResponse(
            {
                "manifest_path": _display_manifest_path(manifest_path),
                "blind_mode": bool(blind),
                "action": action_payload,
                "playback": playback,
                "audits": [entry.model_dump(mode="json") for entry in audits],
            },
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/api/annotation/playback/{action_id}/{view}")
    def get_annotation_playback(action_id: str, view: str, request: Request, manifest: str | None = None):
        if not SAFE_NAME_RE.fullmatch(action_id) or view not in ("front", "side"):
            raise HTTPException(status_code=404, detail="Video not found.")
        manifest_path = _resolve_manifest_path(manifest)
        actions = _load_manifest_actions(manifest_path)
        action = actions.get(action_id)
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found.")
        video_path = _resolve_annotation_video(action, view, manifest_path)
        if video_path is None or not video_path.is_file():
            raise HTTPException(status_code=404, detail=f"{view} video unavailable.")
        preview = _playback_copy(video_path, playback_dir, playback_lock)
        return _file_response(preview, request, "video/mp4")

    @api.post("/api/annotation/action/{action_id}")
    def post_annotation_action(action_id: str, payload: AnnotationUpdatePayload, manifest: str | None = None):
        if not SAFE_NAME_RE.fullmatch(action_id):
            raise HTTPException(status_code=400, detail="Invalid action ID.")
        manifest_path = _resolve_manifest_path(manifest)
        payload_dict = payload.model_dump(exclude_unset=True)
        if default_reviewer_id and not str(payload_dict.get("reviewer_id") or "").strip():
            payload_dict["reviewer_id"] = default_reviewer_id
        with annotation_lock:
            try:
                updated_action, audit_entry = save_action_annotation(
                    manifest_path,
                    audits_path,
                    action_id,
                    payload_dict,
                )
            except KeyError as error:
                raise HTTPException(status_code=404, detail=str(error)) from error
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        return JSONResponse(
            {
                "action": updated_action.model_dump(mode="json"),
                "audit": audit_entry.model_dump(mode="json"),
            },
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/api/annotation/agreement")
    def get_annotation_agreement():
        return JSONResponse(compute_dataset_agreement(audits_path), headers={"Cache-Control": "no-store"})

    @api.get("/api/annotation/pilot-report")
    def get_annotation_pilot_report():
        return JSONResponse(compute_pilot_report(audits_path), headers={"Cache-Control": "no-store"})

    @api.get("/api/movement-analysis")
    def get_movement_analysis():
        mov_path = saved_dir / "movement_analysis.json"
        if not mov_path.is_file():
            return JSONResponse({"available": False}, headers={"Cache-Control": "no-store"})
        return JSONResponse({"available": True, **read_json(mov_path)}, headers={"Cache-Control": "no-store"})

    @api.get("/downloads/movement_analysis.json")
    def download_movement_analysis(request: Request):
        return _file_response(saved_dir / "movement_analysis.json", request, "application/json")

    @api.get("/downloads/evaluation.json")
    def download_eval(request: Request):
        return _file_response(saved_dir / "evaluation.json", request, "application/json")

    @api.get("/downloads/ablations.json")
    def download_ablations(request: Request):
        return _file_response(saved_dir / "ablations.json", request, "application/json")

    @api.get("/downloads/test.jsonl")
    def download_manifest(request: Request):
        manifest_path = _find_saved_manifest("test")
        if manifest_path is None:
            raise HTTPException(status_code=404, detail="Test manifest not found.")
        return _file_response(manifest_path, request, "application/x-ndjson")

    return api
