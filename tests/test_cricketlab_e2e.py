"""End-to-end deterministic PitchLab pipeline, multi-horizon evaluation, ablations, and FastAPI tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from cricketlab.__main__ import build_parser, run as run_cli
from cricketlab.api import create_app
from cricketlab.evaluation import evaluate_bundle, run_ablations
from cricketlab.inference import CricketPredictor
from cricketlab.ingest import generate_synthetic_cricket_dataset, ingest_action, write_synthetic_action_videos
from cricketlab.storage import read_actions
from cricketlab.training import fit_cricket_bundle, save_bundle


class TestCricketLabEndToEnd(unittest.TestCase):
    def test_full_pipeline_bundle_reload_ablations_and_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            summary = generate_synthetic_cricket_dataset(ds_dir, num_players=8, actions_per_player=3, seed=42)
            train = read_actions(summary["manifests"]["train"])
            val = read_actions(summary["manifests"]["validation"])
            test = read_actions(summary["manifests"]["test"])

            # 1. Train causal TCN bundle & save/reload
            bundle = fit_cricket_bundle(
                train,
                val,
                test,
                base_dir=ds_dir,
                backend="mock",
                enable_dino=False,
                temporal_encoder="tcn",
                fusion_mode="gated",
                epochs=10,
                seed=42,
                feature_cache_dir=root / "cache",
            )
            bundle_path = save_bundle(root / "cricketlab.joblib", bundle)
            predictor = CricketPredictor(bundle_path)

            # Standalone evaluation must reject each identity even if all other fields differ.
            for source in (train[0], val[0]):
                for field in ("player_id", "session_id", "action_id", "video_id", "sha256"):
                    candidate = test[0].model_copy(deep=True)
                    if field == "player_id":
                        candidate.player.player_id = source.player.player_id
                    elif field in ("session_id", "action_id"):
                        setattr(candidate, field, getattr(source, field))
                    else:
                        setattr(candidate.cameras["side"], field, getattr(source.cameras["front"], field))
                    with self.subTest(field=field, split=source.split), self.assertRaisesRegex(ValueError, field):
                        evaluate_bundle(predictor, [candidate], root / "rejected")
            reserved = predictor.bundle["reserved_identities"]
            predictor.bundle["reserved_identities"] = {"player_ids": reserved["player_ids"]}
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                evaluate_bundle(predictor, test, root / "rejected")
            predictor.bundle["reserved_identities"] = reserved
            self.assertFalse((root / "rejected").exists())

            # 2. Multi-horizon held-out evaluation with telemetry
            eval_dir = root / "eval"
            report = evaluate_bundle(
                predictor,
                test,
                eval_dir,
                base_dir=ds_dir,
                collect_telemetry=True,
                bootstrap_samples=30,
                seed=42,
            )
            self.assertEqual(report["summary"]["actions"], len(test))
            for h in ("500", "300", "200", "100"):
                self.assertIn(h, report["by_horizon"])
                self.assertIsNotNone(report["by_horizon"][h]["technique"]["macro_f1"])
                self.assertIsNotNone(report["by_horizon"][h]["contact"]["macro_f1"])

            # 3. Baselines 0-5 + Full Model ablation runner
            abl = run_ablations(
                train,
                val,
                test,
                root / "ablations",
                base_dir=ds_dir,
                backend="mock",
                epochs=6,
                seed=42,
                feature_cache_dir=root / "cache",
            )
            self.assertEqual(len(abl["experiments"]), 9)  # Baseline 0, 0b, 1..5, Full Model, Full Model + Aux Dynamics
            self.assertEqual(abl["experiments"][0]["experiment"], "Baseline 0")
            self.assertEqual(abl["experiments"][1]["experiment"], "Baseline 0b")
            self.assertEqual(abl["experiments"][-2]["experiment"], "Full Model")
            self.assertEqual(abl["experiments"][-1]["experiment"], "Full Model + Aux Dynamics")
            self.assertIn("strongest_validation_baseline", abl)
            self.assertIn("paired_vs_strongest_baseline", abl)

            # 4. Deterministic CLI infer on arbitrary paired MP4 filenames
            q_front, q_side, q_contact = write_synthetic_action_videos(
                root / "query_vid",
                action_id="ARB_SHOT",
                technique_level=2,
                contact_class="clean",
                shot_type="cover_drive",
                seed=99,
            )
            parser = build_parser()
            args = parser.parse_args(
                [
                    "infer",
                    "--bundle",
                    str(bundle_path),
                    "--front",
                    str(q_front),
                    "--side",
                    str(q_side),
                    "--contact-ms",
                    "1000",
                    "--output",
                    str(root / "infer_out"),
                ]
            )
            inf_res = run_cli(args)
            self.assertIn(inf_res["shot_verdict"], ("GOOD_TECHNIQUE", "ACCEPTABLE_TECHNIQUE", "POOR_TECHNIQUE", "OUT_OF_DISTRIBUTION"))
            self.assertIn("good", inf_res["technique"])
            self.assertIn("clean", inf_res["contact"])
            self.assertTrue((root / "infer_out" / "prediction.json").is_file())
            self.assertTrue((root / "infer_out" / "telemetry.json").is_file())

            telemetry = json.loads((root / "infer_out" / "telemetry.json").read_text())
            self.assertTrue(all(f["timestamp_ms"] < 1000 for f in telemetry["frames"]))
            for h in ("500", "300", "200", "100"):
                snapshot = telemetry["horizon_predictions"][h]
                self.assertLess(snapshot["prediction_time_ms"], 1000 - int(h))
                self.assertGreater(snapshot["effective_lead_time_ms"], int(h))

            # Alter every modality and quality mask from the exact cutoff onward.
            # Only the generated record ID may differ in the earlier snapshot.
            query = ingest_action(action_id="QUERY_ACTION", player_id="P_QUERY", session_id="S_QUERY",
                                  front_video=q_front, side_video=q_side, contact_ms=1000)
            sequence = predictor.extractor.extract(query)
            self.assertTrue((sequence.frame_ends_ms >= 800).any())
            last = telemetry["horizon_predictions"]["200"]["prediction_time_ms"]
            self.assertTrue((sequence.frame_ends_ms[sequence.timestamps_ms <= last] < 800).all())
            future = sequence.frame_ends_ms >= 800
            self.assertTrue((sequence.timestamps_ms == 800).any())
            for name in sequence.modalities:
                sequence.modalities[name][future] += 100
                sequence.masks[name][future] = 0
            sequence = sequence.prefix(sequence.num_steps)
            with patch.object(predictor.extractor, "extract", return_value=sequence):
                changed = predictor.analyze_action(query, collect_telemetry=False)["horizon_predictions"]["200"]
            original = telemetry["horizon_predictions"]["200"]
            for record in (original, changed):
                record.pop("prediction_id")
            self.assertEqual(original, changed)

            # 5. FastAPI endpoints + async dual-camera video upload + versioned coach review
            (eval_dir / "ablations.json").write_text((root / "ablations" / "ablations.json").read_text(encoding="utf-8"), encoding="utf-8")
            app = create_app(artifacts_dir=eval_dir, jobs_dir=root / "jobs", bundle_path=bundle_path)

            async def _exercise_api() -> None:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    health = await client.get("/api/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(health.json()["product"], "PitchLab")
                    runtime = await client.get("/api/runtime")
                    self.assertEqual(runtime.status_code, 200)
                    self.assertEqual(runtime.json()["product"], "PitchLab")
                    self.assertEqual((await client.get("/drive.png")).headers["content-type"], "image/png")
                    self.assertEqual((await client.get("/api/example/other/000.jpg")).status_code, 404)
                    self.assertEqual((await client.get("/api/example/front/test.json")).status_code, 404)
                    self.assertEqual((await client.get("/api/evaluation")).status_code, 200)
                    self.assertEqual((await client.get("/api/ablations")).status_code, 200)

                    front_bytes = q_front.read_bytes()
                    side_bytes = q_side.read_bytes()
                    # Invalid inputs must return 400 cleanly without leaving orphan job folders
                    bad_contact = await client.post(
                        "/api/analyze",
                        files={"side_video": ("side.mp4", side_bytes, "video/mp4")},
                        data={"contact_ms": "not_a_number"},
                    )
                    self.assertEqual(bad_contact.status_code, 400)
                    bad_shot = await client.post(
                        "/api/analyze",
                        files={"side_video": ("side.mp4", side_bytes, "video/mp4")},
                        data={"shot_type": "invalid_shot"},
                    )
                    self.assertEqual(bad_shot.status_code, 400)
                    bad_review = await client.post(
                        "/api/actions/TEST_ACT/review",
                        json={"reviewer_id": "coach_01", "technique_overall": 99},
                    )
                    self.assertEqual(bad_review.status_code, 400)

                    post_res = await client.post(
                        "/api/analyze",
                        files={
                            "front_video": ("front.mp4", front_bytes, "video/mp4"),
                            "side_video": ("side.mp4", side_bytes, "video/mp4"),
                        },
                        data={"action_name": "Test Cover Drive", "handedness": "right", "contact_ms": str(q_contact)},
                    )
                    self.assertEqual(post_res.status_code, 202)
                    job_id = post_res.json()["id"]
                    action_id = post_res.json()["action_id"]

                    job_payload = None
                    for _ in range(80):
                        poll = await client.get(f"/api/jobs/{job_id}")
                        self.assertEqual(poll.status_code, 200)
                        job_payload = poll.json()
                        if job_payload["status"] in ("complete", "failed"):
                            break
                        await asyncio.sleep(0.1)
                    self.assertEqual(job_payload["status"], "complete", job_payload)
                    self.assertIn("prediction", job_payload)
                    self.assertIn("technique", job_payload["prediction"])
                    self.assertIn("input_quality", job_payload["prediction"])
                    self.assertEqual((await client.get(f"/api/jobs/{job_id}/telemetry")).status_code, 200)

                    rev = await client.post(
                        f"/api/actions/{action_id}/review",
                        json={
                            "reviewer_id": "coach_01",
                            "technique_overall": 2,
                            "contact_class": "clean",
                            "rationale": "Solid stride.",
                        },
                    )
                    self.assertEqual(rev.status_code, 201)
                    reviews = (await client.get(f"/api/actions/{action_id}/reviews")).json()
                    self.assertEqual(len(reviews), 1)
                    self.assertEqual(reviews[0]["reviewer_id"], "coach_01")

            asyncio.run(_exercise_api())


if __name__ == "__main__":
    unittest.main()
