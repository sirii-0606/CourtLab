import io
from pathlib import Path
import tempfile
from threading import Lock
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import dashboard_analysis, serve_dashboard
from shot_prototype.artifacts import digest_file, write_json
from shot_prototype.motion import Sample
from shot_prototype.real import Analysis


class DashboardTest(unittest.TestCase):
    def make_handler(self, path, headers=None):
        handler = object.__new__(serve_dashboard.Dashboard)
        handler.path = path
        handler.headers = headers or {}
        handler.local_request = Mock(return_value=True)
        handler.data, handler.error, handler.log_error, handler.file = Mock(), Mock(), Mock(), Mock()
        return handler

    def test_failed_job_start_releases_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "space.joblib"
            bundle.write_bytes(b"bundle")
            handler = self.make_handler("/api/place?view=active", {
                "X-Dashboard-Request": "1", "Content-Type": "video/mp4", "Content-Length": "1",
            })
            handler.rfile = io.BytesIO(b"x")
            lock = Lock()
            with patch.multiple(serve_dashboard, ROOT=root, JOBS=root / "jobs", BUNDLE=bundle.name, GPU=lock), \
                    patch.object(serve_dashboard, "Thread") as worker:
                worker.return_value.start.side_effect = RuntimeError("Could not start a thread")
                handler.do_POST()
            handler.error.assert_called_once()
            self.assertFalse(lock.locked())

    def test_utf8_results_survive_incomplete_and_corrupt_uploads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            complete = root / ("a" * 32)
            incomplete = root / ("b" * 32)
            corrupt = root / ("c" * 32)
            for folder in (complete, incomplete):
                write_json(folder / "job.json", {"kind": "placement", "status": "complete", "name": "テニス.mp4"})
            corrupt.mkdir()
            (corrupt / "job.json").write_text("{", encoding="utf-8")
            write_json(complete / "placement.json", {"status": "extraction_failure", "error": "球の検出 · é"})
            with patch.object(serve_dashboard, "JOBS", root):
                self.assertEqual([job["name"] for job in serve_dashboard.saved_uploads()], ["テニス.mp4"])
                status = self.make_handler(f"/api/jobs/{complete.name}")
                status.do_GET()
                self.assertEqual(status.data.call_args.args[0]["result"]["error"], "球の検出 · é")
                log = self.make_handler(f"/api/jobs/{complete.name}/console.log")
                log.do_GET()
                log.file.assert_called_once_with(complete / "console.log", content_type="text/plain; charset=utf-8")

    def test_cached_playback_does_not_take_encoder_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "input.mp4"
            video.write_bytes(b"video")
            cached = root / "playback" / f"{digest_file(video)}.mp4"
            cached.parent.mkdir()
            cached.write_bytes(b"preview")
            with patch.multiple(serve_dashboard, JOBS=root, PLAYBACK_LOCK=None):
                self.assertEqual(serve_dashboard.playback_copy(video), cached)

    def test_held_out_worker_skips_corrupt_prior_job_and_keeps_matching_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle.joblib"
            bundle.write_bytes(b"bundle")
            video = root / "テニス.mp4"
            video.write_bytes(b"video")
            manifest = root / "test.jsonl"
            manifest.write_text('{"clip_id": "test", "group": "hold-out", "path": "テニス.mp4"}\n', encoding="utf-8")
            saved = root / ("a" * 32)
            write_json(saved / "job.json", {"kind": "placement", "status": "complete",
                       "bundle_sha256": digest_file(bundle), "name": video.name})
            write_json(saved / "placement.json", {"status": "extraction_failure", "error": "テニス"})
            (saved / "input.mp4").write_bytes(video.read_bytes())
            corrupt = root / ("b" * 32)
            corrupt.mkdir()
            (corrupt / "job.json").write_text("{", encoding="utf-8")
            destination = root / "evaluation"
            with patch.object(dashboard_analysis, "place") as place:
                dashboard_analysis.held_out(Mock(state={"reserved": []}), bundle, manifest, destination)
            place.assert_not_called()
            entries = dashboard_analysis.read_json(destination / "held-out.json")["clips"]
            self.assertEqual(entries[0]["id"], saved.name)
            self.assertTrue(entries[0]["reused"])

    def test_telemetry_saving_and_serving_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_id = "d" * 32
            folder = root / job_id
            samples = [Sample(0, np.zeros((32, 48, 3), np.uint8)), Sample(3, np.zeros((32, 48, 3), np.uint8))]
            analysis = Analysis(samples, 30.0, {}, (0, 0, 1, 1), np.zeros((4, 2), np.float32), 1.0, None, [], False)
            placer = Mock()
            placer.extractor.last_telemetry = {
                "schema_version": 1,
                "frames": [
                    {"sample_pos": 0, "sample_index": 0, "frame_number": 0},
                    {"sample_pos": 1, "sample_index": 1, "frame_number": 3},
                ],
                "analysis": analysis,
            }
            dashboard_analysis.save_telemetry(
                placer,
                {"status": "ok", "region": "GOOD_SHOT", "class_probabilities": {"good": 0.9, "not_good": 0.1},
                 "not_good_probability_threshold": 0.5,
                 "centroid_cosine_similarities": {"good": 0.8, "not_good": -0.7},
                 "ood_distance": 0.05, "ood_threshold": 0.25, "ood_k": 3,
                 "neighbors": [{"clip_id": "ref1", "label": "good", "cosine": 0.92, "path": "/secret/path.mp4"}]},
                folder / "telemetry.json",
                folder / "frames",
                f"/api/jobs/{job_id}/frames",
            )
            saved_t = dashboard_analysis.read_json(folder / "telemetry.json")
            self.assertEqual(saved_t["frames"][0]["frame_image"], f"/api/jobs/{job_id}/frames/00.jpg")
            self.assertNotIn("path", saved_t["classification_rationale"]["neighbors"][0])
            self.assertTrue((folder / "frames" / "00.jpg").is_file())

            write_json(folder / "job.json", {"kind": "placement", "status": "complete", "name": "shot.mp4"})
            write_json(folder / "placement.json", {"status": "ok", "region": "GOOD_SHOT"})
            with patch.object(serve_dashboard, "JOBS", root):
                status = self.make_handler(f"/api/jobs/{job_id}")
                status.do_GET()
                self.assertEqual(status.data.call_args.args[0]["telemetry"], f"/api/jobs/{job_id}/telemetry.json")
                tel = self.make_handler(f"/api/jobs/{job_id}/telemetry.json")
                tel.do_GET()
                tel.file.assert_called_once_with(folder / "telemetry.json", content_type="application/json")
                frame = self.make_handler(f"/api/jobs/{job_id}/frames/00.jpg")
                frame.do_GET()
                frame.file.assert_called_once_with(folder / "frames" / "00.jpg")
                missing = self.make_handler(f"/api/jobs/{'e' * 32}/telemetry.json")
                missing.file.side_effect = FileNotFoundError
                missing.do_GET()
                missing.error.assert_called_once_with(404, "File not found.")

    def test_clip_video_path_prefers_override_directory_when_present(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local_clip = root / "local" / "shot.mp4"
            override_dir = root / "override"
            override_dir.mkdir()
            clip = Mock(path=local_clip)
            with patch.object(serve_dashboard, "VIDEOS_DIR", override_dir):
                self.assertEqual(serve_dashboard.clip_video_path(clip), local_clip)
                override_clip = override_dir / "shot.mp4"
                override_clip.write_bytes(b"mp4")
                self.assertEqual(serve_dashboard.clip_video_path(clip), override_clip)
