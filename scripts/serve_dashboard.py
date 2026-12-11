"""Serve the v4.2 dashboard and run inference on this computer."""

import argparse
from functools import lru_cache
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from shot_prototype.artifacts import atomic_write, digest_file, read_json, read_manifest, write_json


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
LOCAL_EVALUATION = (
    Path(os.environ["COURT_LAB_LOCAL_EVALUATION"])
    if os.environ.get("COURT_LAB_LOCAL_EVALUATION")
    else ROOT / "runs/my-v42-test"
)
SAVED = LOCAL_EVALUATION if (LOCAL_EVALUATION / "evaluation.json").is_file() else ROOT / "artifacts/v4.2"
JOBS = Path(os.environ["COURT_LAB_JOBS_DIR"]) if os.environ.get("COURT_LAB_JOBS_DIR") else ROOT / "runs/dashboard"
VIDEOS_DIR = Path(os.environ["COURT_LAB_VIDEOS_DIR"]) if os.environ.get("COURT_LAB_VIDEOS_DIR") else None
BUNDLE = os.environ.get("COURT_LAB_BUNDLE") or "runs/tennis-quality-v4.2-pilot300.joblib"
TEST_MANIFEST = "data/testing/test.jsonl"
MANIFEST = TEST_MANIFEST if (ROOT / TEST_MANIFEST).is_file() else "data/rubric-v4/test-pilot-300-final.jsonl"
MAX_VIDEO_BYTES = 200 * 1024**2
GPU = Lock()
PLAYBACK_LOCK = Lock()
JOB_ID = re.compile(r"[0-9a-f]{32}")


def clip_video_path(clip):
    """Resolve a test clip video path, checking an optional cloud volume directory first."""
    if VIDEOS_DIR is not None:
        candidate = VIDEOS_DIR / clip.path.name
        if candidate.is_file():
            return candidate
    return clip.path


@lru_cache(maxsize=1)
def test_clips():
    return read_manifest(ROOT / MANIFEST)


@lru_cache(maxsize=1024)
def video_digest(path, size, modified_ns):
    return digest_file(path)


def playback_copy(path):
    """Encode a local browser preview once per source digest, retaining the input bytes."""
    stat = path.stat()
    key = video_digest(path, stat.st_size, stat.st_mtime_ns)
    output = JOBS / "playback" / f"{key}.mp4"
    if output.is_file():
        return output
    with PLAYBACK_LOCK:
        if not output.is_file():
            def encode(temporary):
                from imageio_ffmpeg import get_ffmpeg_exe

                subprocess.run([
                    get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?", "-vf",
                    "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-threads", "2",
                    "-c:a", "aac", "-movflags", "+faststart", str(temporary),
                ], check=True)
            atomic_write(output, encode)
    return output


def job_command(folder, kind):
    output = folder.relative_to(ROOT).as_posix()
    command = ["bash", "scripts/run_real_wsl.sh"]
    if os.name == "nt":
        command = ["wsl", "-d", "Ubuntu", "--", "env", "HF_HUB_OFFLINE=1", "OPENBLAS_NUM_THREADS=3",
                   "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", *command]
    arguments = ["dashboard-analysis"]
    if kind in ('heldout_uploads', 'batch'):
        arguments.extend(['--manifest', MANIFEST])
    if kind == 'batch':
        arguments.append('--evaluate')
    return [*command, *arguments, "--bundle", BUNDLE, "--output", output]


def run_job(folder, job):
    info = folder / "job.json"
    kind = job["kind"]
    try:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "OPENBLAS_NUM_THREADS": "3",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        with (folder / "console.log").open("wb") as log:
            completed = subprocess.run(job_command(folder, kind), cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, check=False)
        expected = folder / {"batch": "evaluation.json", "placement": "placement.json", "heldout_uploads": "held-out.json"}[kind]
        if completed.returncode or not expected.is_file():
            raise RuntimeError("The model could not complete this run. Open the run log for details.")
        write_json(info, {**job, "status": "complete"})
    except (OSError, RuntimeError, ValueError) as error:
        write_json(info, {**job, "status": "failed", "error": str(error)})
    finally:
        GPU.release()


def public_row(row):
    return {**{key: value for key, value in row.items() if key not in {"embedding", "plot", "neighbors"}},
            "neighbors": [{key: value for key, value in neighbor.items() if key != "path"}
                          for neighbor in row.get("neighbors", ())]}


def evaluation(folder):
    report = read_json(folder / "evaluation.json")
    rows = []
    for index, (clip, row) in enumerate(zip(test_clips(), report["clips"], strict=True)):
        if clip.clip_id != row["clip_id"]:
            raise ValueError("Evaluation rows do not match the held-out manifest")
        pose = f"pose/{index:06}.jpg"
        telemetry = f"telemetry/{index:06}.json"
        pose_url = f"/media/{index}/pose" if folder == SAVED else f"/api/jobs/{folder.name}/{pose}"
        telemetry_url = f"/media/{index}/telemetry" if folder == SAVED else f"/api/jobs/{folder.name}/{telemetry}"
        rows.append({**public_row(row), "index": index,
                     "video": f"/media/{index}/video" if clip_video_path(clip).is_file() else None,
                     "pose": pose_url if (folder / pose).is_file() else None,
                     "telemetry": telemetry_url if (folder / telemetry).is_file() else None})
    return {"summary": report["summary"], "clips": rows,
            "test_manifest": "/downloads/test.jsonl" if MANIFEST == TEST_MANIFEST else None}


def saved_uploads():
    uploads = []
    for file in JOBS.glob("*/job.json"):
        if not JOB_ID.fullmatch(file.parent.name):
            continue
        try:
            job = read_json(file)
            if job["kind"] != "placement":
                continue
            if job["status"] == "complete":
                placement = read_json(file.parent / "placement.json")
                job["region"] = placement.get("region", placement["status"])
            uploads.append((file.stat().st_mtime_ns, {**job, "id": file.parent.name}))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return [job for _, job in sorted(uploads, key=lambda entry: entry[0], reverse=True)]


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.local_request():
            return self.error(403, "Use the dashboard’s local address.")
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        try:
            if path in ("/", "/app.js", "/styles.css"):
                return self.file(WEB / ("index.html" if path == "/" else path[1:]))
            if path == "/api/evaluation":
                return self.data(evaluation(SAVED))
            if path == "/downloads/test.jsonl" and MANIFEST == TEST_MANIFEST:
                return self.file(ROOT / MANIFEST, content_type="application/x-ndjson")
            if path == "/downloads/evaluation.json":
                return self.file(SAVED / "evaluation.json")
            if path == "/api/uploads":
                return self.data(saved_uploads())
            if path == '/api/held-out-uploads':
                pointer = JOBS / 'held-out-job.json'
                return self.data(read_json(pointer) if pointer.is_file() else {})
            if path == "/media/map":
                return self.file(SAVED / "held-out-embeddings.png")
            if len(parts) >= 3 and parts[0] == "media" and re.fullmatch(r"[0-9]{1,5}", parts[1]):
                index = int(parts[1])
                clips = test_clips()
                if index < len(clips):
                    if len(parts) == 3:
                        video_path = clip_video_path(clips[index])
                        if parts[2] == "playback":
                            return self.file(playback_copy(video_path))
                        if parts[2] == "telemetry":
                            return self.file(SAVED / "telemetry" / f"{index:06}.json",
                                             content_type="application/json")
                        files = {"video": video_path, "pose": SAVED / "pose" / f"{index:06}.jpg",
                                 "plot": SAVED / "plots" / f"{index:06}.png"}
                        if parts[2] in files:
                            return self.file(files[parts[2]])
                    if (len(parts) == 4 and parts[2] == "frames" and
                            re.fullmatch(r"[0-9]{2,6}\.jpg", parts[3])):
                        return self.file(SAVED / "frames" / f"{index:06}" / parts[3])
            if len(parts) >= 3 and parts[:2] == ["api", "jobs"] and JOB_ID.fullmatch(parts[2]):
                folder = JOBS / parts[2]
                if len(parts) == 3:
                    status = read_json(folder / "job.json")
                    progress = folder / "progress.json"
                    if progress.is_file():
                        status["progress"] = read_json(progress)
                    telemetry = folder / 'analysis.json'
                    if telemetry.is_file():
                        status['analysis'] = read_json(telemetry)
                    if status["status"] == "complete":
                        if status['kind'] == 'heldout_uploads':
                            status['result'] = read_json(folder / 'held-out.json')
                        else:
                            status["result"] = (evaluation(folder) if status["kind"] == "batch" else
                                                public_row(read_json(folder / "placement.json")))
                            if status["kind"] == "placement" and (folder / "telemetry.json").is_file():
                                status["telemetry"] = f"/api/jobs/{parts[2]}/telemetry.json"
                    return self.data(status)
                if len(parts) == 4 and parts[3] == "playback":
                    return self.file(playback_copy(folder / "input.mp4"))
                if len(parts) == 4 and parts[3] == "console.log":
                    return self.file(folder / parts[3], content_type="text/plain; charset=utf-8")
                if len(parts) == 4 and parts[3] == "telemetry.json":
                    return self.file(folder / "telemetry.json", content_type="application/json")
                if len(parts) == 4 and parts[3] in {"evaluation.json", "placement.png", "input.mp4", "live.jpg", "contact.jpg"}:
                    return self.file(folder / parts[3])
                if (len(parts) == 5 and parts[3] == "telemetry" and re.fullmatch(r"[0-9]{6}\.json", parts[4])):
                    return self.file(folder / "telemetry" / parts[4], content_type="application/json")
                if (len(parts) == 5 and parts[3] == "frames" and re.fullmatch(r"[0-9]{2,6}\.jpg", parts[4])):
                    return self.file(folder / "frames" / parts[4])
                if (len(parts) == 5 and parts[3] == "plots" and re.fullmatch(r"[0-9]{6}\.png", parts[4])):
                    return self.file(folder / "plots" / parts[4])
                if (len(parts) == 5 and parts[3] == "pose" and re.fullmatch(r"[0-9]{6}\.jpg", parts[4])):
                    return self.file(folder / "pose" / parts[4])
                if (len(parts) == 6 and parts[3] == "frames" and re.fullmatch(r"[0-9]{6}", parts[4]) and
                        re.fullmatch(r"[0-9]{2,6}\.jpg", parts[5])):
                    return self.file(folder / "frames" / parts[4] / parts[5])
        except FileNotFoundError:
            pass
        except (ImportError, subprocess.CalledProcessError, RuntimeError):
            return self.error(422, "Could not prepare a browser preview. The original video is available to download.")
        except (OSError, ValueError):
            return self.error(500, "Could not read the saved results.")
        self.error(404, "File not found.")

    def do_POST(self):
        if not self.local_request() or self.headers.get("X-Dashboard-Request") != "1":
            return self.error(403, "Use the dashboard to submit jobs.")
        path = urlsplit(self.path).path
        kind = {"/api/place": "placement", "/api/batch": "batch", '/api/held-out-uploads': 'heldout_uploads'}.get(path)
        if kind is None:
            return self.error(404, "Unknown request.")
        if kind != "placement":
            missing = sum(not clip_video_path(clip).is_file() for clip in test_clips())
            if missing:
                return self.data({"error": f"Restore the {missing} missing test videos before rerunning the full set.",
                                  "missing_videos": missing}, 409)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.error(400, "Invalid request length.")
        if kind == "placement" and (not 0 < length <= MAX_VIDEO_BYTES or
                                    self.headers.get("Content-Type") != "video/mp4"):
            return self.error(400, "Choose an MP4 video under 200 MB.")
        if not GPU.acquire(blocking=False):
            return self.error(409, "The GPU is already processing a run.")
        started = False
        job = None
        try:
            folder = JOBS / uuid4().hex
            folder.mkdir(parents=True)
            if kind == "placement":
                with (folder / "input.mp4").open("wb") as video:
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024**2))
                        if not chunk:
                            raise OSError("The upload ended early.")
                        video.write(chunk)
                        remaining -= len(chunk)
            job = {"kind": kind, "status": "running", "bundle_sha256": digest_file(ROOT / BUNDLE)}
            if kind == "placement":
                job["name"] = unquote(self.headers.get("X-Clip-Name", ""))[:180] or "Uploaded clip"
            write_json(folder / "job.json", job)
            if kind == 'heldout_uploads':
                write_json(JOBS / 'held-out-job.json', {'id': folder.name})
            Thread(target=run_job, args=(folder, job), daemon=True).start()
            started = True
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Could not start a run: %s", error)
            if job is not None and (folder / "job.json").is_file():
                try:
                    write_json(folder / "job.json", {**job, "status": "failed", "error": str(error)})
                except (OSError, ValueError):
                    self.log_error("Could not save the failed job status")
            return self.error(500, "The run could not be started.")
        finally:
            if not started:
                GPU.release()
        self.data({"id": folder.name}, 202)

    def local_request(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return (host in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                and origin in {None, f"http://{host}"})

    def error(self, status, message):
        self.data({"error": message}, status)

    def data(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def file(self, path, content_type=None):
        with path.open("rb") as source:
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                if not match or int(match[1]) >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                start, end = int(match[1]), min(int(match[2] or end), end)
                if end < start:
                    return self.error(416, "Invalid media range.")
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", content_type or mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                if requested:
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = source.read(min(remaining, 1024**2))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                else:
                    shutil.copyfileobj(source, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    args = parser.parse_args()
    with DashboardServer(("127.0.0.1", args.port), Dashboard) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Tennis testing dashboard at {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
