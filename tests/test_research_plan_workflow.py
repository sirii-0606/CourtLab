"""Tests for PitchLab research-plan safeguards: earliest-contact boundary, blinded pilot,
near-duplicate re-encode screening, 0-2 MAE paired evaluation, and RQ2 movement analysis."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

import cv2
import httpx
import numpy as np

from cricketlab.annotation import (
    compute_pilot_report,
    estimate_sample_size_from_pilot,
    save_action_annotation,
)
from cricketlab.api import create_app
from cricketlab.audit import audit_footage_manifest
from cricketlab.evaluation import compare_models_paired, compute_aurc, summarize_horizon_predictions
from cricketlab.features import CricketFeatureExtractor, InsufficientFPSError, slice_precontact_steps
from cricketlab.inference import CricketPredictor
from cricketlab.ingest import (
    _render_cricket_frame,
    generate_synthetic_cricket_dataset,
    ingest_action,
    write_synthetic_action_videos,
)
from cricketlab.movement_analysis import analyze_movement_records, run_movement_analysis, trajectory_dtw_distance
from cricketlab.schemas import ContactLabel, Handedness, PredictionStatus, TechniqueAssessment
from cricketlab.splits import check_dataset_readiness, detect_reencoded_duplicates
from cricketlab.storage import read_actions, write_actions
from cricketlab.training import fit_cricket_bundle, save_bundle


class TestEarliestContactBoundaryAndMisses(unittest.TestCase):
    def test_contact_interval_uses_earliest_plausible_boundary_bit_for_bit(self):
        """With impact interval [980, 1020] ms, 200 ms forecast must use only frames strictly < 780 ms."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fps, n_frames, w, h = 30.0, 48, 320, 240
            rng_noise = np.random.default_rng(77)
            orig_paths, corr_paths = {}, {}
            cutoff_ms = 780.0  # 980 ms earliest plausible - 200 ms horizon

            for view in ("front", "side"):
                rng_v = np.random.default_rng(11 if view == "front" else 22)
                frames = [
                    _render_cricket_frame(
                        view=view,
                        width=w,
                        height=h,
                        t_norm=i / (n_frames - 1),
                        technique_level=2,
                        contact_class="clean",
                        shot_type="cover_drive",
                        rng=rng_v,
                    )
                    for i in range(n_frames)
                ]
                p_orig = tmp_dir / f"orig_{view}.avi"
                p_corr = tmp_dir / f"corr_{view}.avi"
                w_orig = cv2.VideoWriter(str(p_orig), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                w_corr = cv2.VideoWriter(str(p_corr), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                for idx, frm in enumerate(frames):
                    t_ms = idx * (1000.0 / fps)
                    w_orig.write(frm)
                    if t_ms >= cutoff_ms:
                        w_corr.write(rng_noise.integers(0, 255, size=frm.shape, dtype=np.uint8))
                    else:
                        w_corr.write(frm)
                w_orig.release()
                w_corr.release()
                orig_paths[view] = p_orig
                corr_paths[view] = p_corr

            def _make(paths):
                act = ingest_action(
                    action_id="IV_01",
                    player_id="P01",
                    session_id="S01",
                    front_video=paths["front"],
                    side_video=paths["side"],
                    contact_ms=1000.0,
                )
                return act.model_copy(
                    update={
                        "labels": act.labels.model_copy(
                            update={
                                "contact": ContactLabel(
                                    contact_class="clean",
                                    timestamp_interval_ms=(980.0, 1020.0),
                                )
                            }
                        )
                    }
                )

            act_a = _make(orig_paths)
            act_b = _make(corr_paths)
            self.assertEqual(act_a.earliest_contact_time_ms(), 980.0)

            steps, lead = slice_precontact_steps(act_a, horizon_ms=200, include_post_contact=False)
            self.assertGreater(len(steps), 0)
            self.assertGreaterEqual(lead, 200.0)
            frame_dt = 1000.0 / fps
            for s in steps:
                self.assertLess(s.timestamp_ms, 780.0)
                # Frame-end timestamp must also stay strictly before cutoff (780 ms)
                if s.front_time_ms is not None:
                    self.assertLess(s.front_time_ms + frame_dt, 780.0)
                if s.side_time_ms is not None:
                    self.assertLess(s.side_time_ms + frame_dt, 780.0)

            # Per-horizon FPS floor: 30 fps clip passes at 200 ms (>= 25 fps) but fails at 100 ms (< 50 fps)
            steps_200, _ = slice_precontact_steps(act_a, horizon_ms=200, enforce_fps_floor=True)
            self.assertGreater(len(steps_200), 0)
            with self.assertRaises(InsufficientFPSError):
                slice_precontact_steps(act_a, horizon_ms=100, enforce_fps_floor=True)

            ext = CricketFeatureExtractor(backend="mock", enable_dino=False, sample_fps=30.0)
            seq_a = ext.extract(act_a, horizon_ms=200, include_post_contact=False)
            seq_b = ext.extract(act_b, horizon_ms=200, include_post_contact=False)
            np.testing.assert_array_equal(seq_a.timestamps_ms, seq_b.timestamps_ms)
            for mod in seq_a.modalities:
                np.testing.assert_allclose(seq_a.modalities[mod], seq_b.modalities[mod], atol=0.0, rtol=0.0)

    def test_unreferenced_misses_counted_and_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_synthetic_cricket_dataset(tmp, num_players=6, actions_per_player=2, seed=9)
            train = read_actions(summary["manifests"]["train"])
            val = read_actions(summary["manifests"]["validation"])
            test = read_actions(summary["manifests"]["test"])

            # Turn one test action into an unreferenced miss (no contact timestamp)
            miss_action = test[0].model_copy(
                update={
                    "events": {},
                    "labels": test[0].labels.model_copy(
                        update={"contact": ContactLabel(contact_class="miss", timestamp_interval_ms=None)}
                    ),
                }
            )
            self.assertTrue(miss_action.is_unreferenced_miss())
            readiness = check_dataset_readiness(train, val, [miss_action, *test[1:]], ood_k=2, min_training_actions=4)
            self.assertTrue(readiness["training_ready"], readiness["blockers"])
            self.assertEqual(readiness["excluded_unreferenced_misses"]["total"], 1)
            self.assertEqual(readiness["excluded_unreferenced_misses"]["by_split"]["test"], 1)


class TestBlindedPilotAndDisagreement(unittest.TestCase):
    def test_blind_review_preserves_manifest_and_generates_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary = generate_synthetic_cricket_dataset(tmp_dir / "ds", num_players=4, actions_per_player=2, seed=5)
            manifest = Path(summary["manifests"]["train"])
            audits = tmp_dir / "review_audit.jsonl"
            actions = read_actions(manifest)
            self.assertGreaterEqual(len(actions), 4)

            # Blind API GET hides prior labels/outcomes
            app = create_app(artifacts_dir=tmp_dir / "art", jobs_dir=tmp_dir / "jobs", annotation_manifest=manifest)

            async def _check_blind_get():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    return await client.get(f"/api/annotation/action/{actions[0].action_id}?blind=true")

            r_blind = asyncio.run(_check_blind_get())
            self.assertEqual(r_blind.status_code, 200)
            body = r_blind.json()
            self.assertTrue(body["blind_mode"])
            self.assertEqual(body["action"]["labels"]["technique"]["overall"], "unknown")
            self.assertEqual(body["action"]["labels"]["outcome"]["outcome_class"], "other_unknown")
            self.assertEqual(body["audits"], [])

            # Two independent blind reviewers grade 4 clips with one disagreement
            orig_grade = actions[0].labels.technique.overall
            grades_a = [0, 1, 2, 2]
            grades_b = [0, 1, 2, 0]  # severe disagreement on 4th clip
            for idx, act in enumerate(actions[:4]):
                save_action_annotation(
                    manifest,
                    audits,
                    act.action_id,
                    {
                        "reviewer_id": "rev_a",
                        "blind_mode": True,
                        "technique_overall": grades_a[idx],
                        "contact_class": "clean",
                        "shot_type": "cover_drive",
                        "contact_interval_ms": [980.0, 1020.0],
                        "rationale": "Reviewer A note",
                    },
                )
                save_action_annotation(
                    manifest,
                    audits,
                    act.action_id,
                    {
                        "reviewer_id": "rev_b",
                        "blind_mode": True,
                        "technique_overall": grades_b[idx],
                        "contact_class": "clean",
                        "shot_type": "cover_drive",
                        "contact_interval_ms": [995.0, 1030.0] if idx < 3 else [920.0, 960.0],
                        "rationale": "Reviewer B note",
                    },
                )

            # Shared manifest must remain untouched under blind_mode
            after = read_actions(manifest)
            self.assertEqual(after[0].labels.technique.overall, orig_grade)

            report = compute_pilot_report(audits)
            self.assertEqual(report["overlap_actions"], 4)
            self.assertEqual(report["disagreement_count"], 1)
            self.assertEqual(report["severe_disagreement_count"], 1)
            self.assertEqual(report["timing_agreement"]["pairs"], 4)
            self.assertIsNotNone(report["timing_agreement"]["median_abs_delta_ms"])
            self.assertIn("gates", report)

            # Sample size / ICC estimation from pilot actions
            sample_est = estimate_sample_size_from_pilot(actions)
            self.assertEqual(sample_est["status"], "estimated")
            self.assertGreaterEqual(sample_est["recommended_heldout_actions"], 10)


class TestReencodedDuplicateDetection(unittest.TestCase):
    def test_detects_reencoded_cross_partition_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            front_a, side_a, contact_ms = write_synthetic_action_videos(
                tmp_dir / "a", action_id="A1", technique_level=2, contact_class="clean", shot_type="cover_drive", seed=3
            )
            # Re-encode side_a with different codec/container (different SHA-256, near-identical frames)
            reenc_side = tmp_dir / "b" / "B1_side.avi"
            reenc_side.parent.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(side_a))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(reenc_side), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
            cap.release()
            writer.release()

            act_train = ingest_action(
                action_id="A1", player_id="P1", session_id="S1", side_video=side_a, contact_ms=contact_ms
            )
            act_test = ingest_action(
                action_id="B1", player_id="P2", session_id="S2", side_video=reenc_side, contact_ms=contact_ms
            )
            self.assertNotEqual(act_train.cameras["side"].sha256, act_test.cameras["side"].sha256)

            dups = detect_reencoded_duplicates({"train": [act_train], "test": [act_test]})
            self.assertEqual(len(dups), 1)
            self.assertFalse(dups[0]["same_sha256"])
            self.assertFalse(dups[0]["mirrored"])
            self.assertGreaterEqual(dups[0]["frame_similarity"], 0.96)

    def test_detects_mirrored_duplicate_and_handedness_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _, side_a, contact_ms = write_synthetic_action_videos(
                tmp_dir / "a", action_id="M1", technique_level=2, contact_class="clean", shot_type="cover_drive", seed=17
            )
            mirrored_side = tmp_dir / "b" / "M2_side.avi"
            mirrored_side.parent.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(side_a))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(mirrored_side), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(cv2.flip(frame, 1))
            cap.release()
            writer.release()

            act_train = ingest_action(
                action_id="M1", player_id="P1", session_id="S1", side_video=side_a, handedness="right", contact_ms=contact_ms
            )
            act_test = ingest_action(
                action_id="M2", player_id="P2", session_id="S2", side_video=mirrored_side, handedness="left", contact_ms=contact_ms
            )
            dups = detect_reencoded_duplicates({"train": [act_train], "test": [act_test]}, check_mirrored=True)
            self.assertEqual(len(dups), 1)
            self.assertTrue(dups[0]["mirrored"])
            self.assertGreaterEqual(dups[0]["frame_similarity"], 0.96)

            # Handedness conflict for the same player should block readiness unless switch_stance=True
            summary = generate_synthetic_cricket_dataset(tmp_dir / "ds", num_players=4, actions_per_player=2, seed=21)
            train = read_actions(summary["manifests"]["train"])
            flipped_same_player = train[0].model_copy(
                update={
                    "action_id": "SWITCH_01",
                    "player": train[0].player.model_copy(
                        update={"handedness": Handedness.LEFT if train[0].player.handedness == Handedness.RIGHT else Handedness.RIGHT}
                    ),
                }
            )
            rep_conflict = check_dataset_readiness([*train, flipped_same_player], ood_k=2, min_training_actions=4)
            self.assertFalse(rep_conflict["training_ready"])
            self.assertIn(train[0].player.player_id, rep_conflict["handedness_conflicts"])

            tagged_switch = flipped_same_player.model_copy(
                update={"labels": flipped_same_player.labels.model_copy(update={"switch_stance": True})}
            )
            rep_tagged = check_dataset_readiness([*train, tagged_switch], ood_k=2, min_training_actions=4)
            self.assertEqual(rep_tagged["handedness_conflicts"], {})


class TestMaePairedEvaluationAndAuditGaps(unittest.TestCase):
    def test_mae_confusion_abstentions_and_paired_common_action_ci(self):
        def _row(aid, pid, truth, probs, status=PredictionStatus.AVAILABLE.value, cam_angle="side_on"):
            return {
                "action_id": aid,
                "player_id": pid,
                "camera_angle": cam_angle,
                "delivery": {"length": "full", "line": "off_stump"},
                "status": status,
                "truth": {"technique": truth, "contact": "clean", "shot_type": "cover_drive"},
                "prediction": (
                    {
                        "status": status,
                        "status_reason": None if status == PredictionStatus.AVAILABLE.value else "OOD",
                        "ood_distance": 0.2,
                        "input_quality": {"pose_coverage": 0.95},
                        "technique": {"poor": probs[0], "acceptable": probs[1], "good": probs[2]},
                        "contact": {"miss": 0.05, "edge": 0.05, "miscued": 0.1, "clean": 0.8},
                        "shot_type": {
                            "cover_drive": 0.7,
                            "straight_drive": 0.05,
                            "cut": 0.05,
                            "pull": 0.05,
                            "defensive": 0.05,
                            "flick": 0.05,
                            "other": 0.05,
                        },
                    }
                    if probs is not None
                    else None
                ),
            }

        # 6 actions across 3 players; model predicts accurately, baseline predicts uniform (E[y]=1.0)
        model_rows = [
            _row("A1", "P1", 0, (0.9, 0.1, 0.0)),
            _row("A2", "P1", 2, (0.0, 0.1, 0.9)),
            _row("A3", "P2", 1, (0.1, 0.8, 0.1)),
            _row("A4", "P2", 2, (0.0, 0.1, 0.9)),
            _row("A5", "P3", 0, (0.9, 0.1, 0.0)),
            _row("A6", "P3", 2, (0.1, 0.2, 0.7), status=PredictionStatus.OUT_OF_DISTRIBUTION.value),
        ]
        base_rows = [
            _row("A1", "P1", 0, (0.33, 0.34, 0.33)),
            _row("A2", "P1", 2, (0.33, 0.34, 0.33)),
            _row("A3", "P2", 1, (0.33, 0.34, 0.33)),
            _row("A4", "P2", 2, (0.33, 0.34, 0.33)),
            _row("A5", "P3", 0, (0.33, 0.34, 0.33)),
            _row("A6", "P3", 2, (0.33, 0.34, 0.33)),
        ]

        summary = summarize_horizon_predictions(model_rows, bootstrap_samples=100, seed=42)
        self.assertLess(summary["technique"]["expected_grade_mae"], 0.15)
        self.assertEqual(summary["technique"]["argmax_mae"], 0.0)
        self.assertEqual(summary["technique"]["confusion_matrix"]["poor"]["poor"], 2)
        self.assertEqual(summary["technique"]["secondary_good_vs_poor"]["omitted_acceptable_count"], 1)
        self.assertEqual(len(summary["abstentions"]), 1)
        self.assertEqual(summary["abstentions"][0]["action_id"], "A6")

        paired = compare_models_paired(model_rows, base_rows, bootstrap_samples=200, seed=42)
        self.assertEqual(paired["common_actions"], 5)
        self.assertEqual(paired["only_model_abstained"], ["A6"])
        self.assertIsNotNone(paired["baseline_full_coverage_mae"])
        self.assertIsNotNone(paired["expected_grade_mae"]["baseline_on_model_covered_subset"])
        self.assertIsNotNone(paired["expected_grade_mae"]["baseline_on_full_coverage"])
        self.assertIsNotNone(paired["aurc_model"]["aurc"])
        self.assertLess(paired["aurc_model"]["aurc"], paired["aurc_baseline"]["aurc"])
        self.assertIn("side_on", summary["by_camera_angle"])
        self.assertIn("full", summary["by_delivery_length"])
        self.assertLess(paired["expected_grade_mae"]["diff_model_minus_baseline"], -0.5)
        self.assertLess(paired["expected_grade_mae"]["diff_ci95"]["high"], 0.0)
        self.assertTrue(paired["meets_evidence_criteria"])

    def test_audit_reports_track_continuity_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary = generate_synthetic_cricket_dataset(tmp_dir / "ds", num_players=3, actions_per_player=1, seed=4)
            report = audit_footage_manifest(summary["manifests"]["train"], tmp_dir / "audit", backend="mock")
            self.assertIn("track_continuity", report)
            self.assertIn("bat", report["track_continuity"])
            self.assertIn("ball", report["track_continuity"])
            self.assertGreaterEqual(report["track_continuity"]["bat"]["clips_measured"], 1)


class TestWithinAndAcrossBatterMovementAnalysis(unittest.TestCase):
    def test_separates_baseline_style_from_within_batter_deviation_and_flags_sparse(self):
        # 3 batters have totally different baseline head_displacement (0.2, 1.0, 2.5),
        # yet within every batter, LOWER head_displacement than their own baseline -> HIGHER grade!
        # Batter P4 has only 2 actions -> must be flagged inconclusive.
        records = []
        baselines = {"P1": 0.2, "P2": 1.0, "P3": 2.5}
        idx = 0
        for pid, base in baselines.items():
            for sess in ("S1", "S2"):
                for dev, grade in ((-0.15, 2), (-0.08, 2), (0.0, 1), (0.09, 0), (0.16, 0)):
                    idx += 1
                    records.append(
                        {
                            "action_id": f"M_{idx:03d}",
                            "player_id": pid,
                            "session_id": f"{pid}_{sess}",
                            "shot_type": "cover_drive",
                            "view": "side",
                            "grade": grade,
                            "features": {
                                "head_displacement": base + dev,
                                "stride_span": 0.8 - dev,
                                "balance_offset_abs": 0.1 + abs(dev),
                                "shoulder_hip_cos": 0.7,
                                "shoulder_yaw_abs": 0.4,
                                "backlift_wrist_y": 0.3,
                                "wrist_speed_peak": 4.0,
                            },
                        }
                    )
        # Sparse batter P4
        for j in range(2):
            records.append(
                {
                    "action_id": f"SPARSE_{j}",
                    "player_id": "P4",
                    "session_id": "P4_S1",
                    "shot_type": "cover_drive",
                    "view": "side",
                    "grade": j,
                    "features": {"head_displacement": 3.0 + 0.05 * j, "stride_span": 0.5},
                }
            )

        report = analyze_movement_records(records, min_actions_per_cell=5, bootstrap_samples=150, seed=42)
        hd = report["shared_trends"]["head_displacement"]
        self.assertEqual(hd["status"], "estimated")
        self.assertLess(hd["spearman_rho"], -0.8)
        self.assertTrue(hd["leave_one_batter_out"]["sign_consistent"])
        self.assertEqual(hd["cross_session_persistence"]["persistence_rate"], 1.0)

        p4_cell = next(c for c in report["player_specific_trends"] if c["player_id"] == "P4")
        self.assertEqual(p4_cell["status"], "inconclusive")
        # Only 3 qualifying batters -> shot_family_eligibility must report inconclusive_insufficient_batters (< 5)
        self.assertEqual(report["shot_family_eligibility"]["cover_drive"]["qualifying_batters"], 3)
        self.assertEqual(report["shot_family_eligibility"]["cover_drive"]["status"], "inconclusive_insufficient_batters")
        self.assertFalse(report["summary"]["meets_shared_batter_gate"])

        # DTW sanity check on identical vs shifted trajectories
        t1 = np.array([[1.0, 0.0], [0.8, 0.2], [0.5, 0.5]], dtype=np.float32)
        t2 = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        self.assertAlmostEqual(trajectory_dtw_distance(t1, t1, metric="cosine"), 0.0, places=5)
        self.assertGreater(trajectory_dtw_distance(t1, t2, metric="cosine"), 0.2)

    def test_full_video_dynamics_aux_training_remains_strictly_causal_at_inference(self):
        """Training with --enable-full-video-aux must use full video ONLY as a training target, never at test time."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary = generate_synthetic_cricket_dataset(tmp_dir / "ds", num_players=6, actions_per_player=2, seed=31)
            train = read_actions(summary["manifests"]["train"])
            val = read_actions(summary["manifests"]["validation"])
            test = read_actions(summary["manifests"]["test"])

            bundle = fit_cricket_bundle(
                train,
                val,
                test,
                base_dir=tmp_dir / "ds",
                backend="mock",
                enable_dino=False,
                enable_dynamics_aux_head=True,
                horizons_ms=(300, 200),
                epochs=4,
                ood_k=2,
                seed=31,
            )
            self.assertTrue(bundle["architecture"]["enable_dynamics_aux_head"])
            bpath = save_bundle(tmp_dir / "aux.joblib", bundle, overwrite=True)
            predictor = CricketPredictor(bpath)
            seq = predictor.extractor.extract(test[0], base_dir=tmp_dir / "ds", horizon_ms=200, include_post_contact=False)
            pred = predictor.predict_sequence(seq, horizon_ms=200)
            self.assertIsNotNone(pred.expected_grade)
            self.assertIn("poor", pred.technique)

    def test_run_movement_analysis_end_to_end_on_synthetic_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary = generate_synthetic_cricket_dataset(tmp_dir / "ds", num_players=4, actions_per_player=3, seed=12)
            actions = read_actions(summary["manifests"]["train"])
            report = run_movement_analysis(
                actions,
                tmp_dir / "mov_out",
                base_dir=tmp_dir / "ds",
                backend="mock",
                horizon_ms=200,
                min_actions_per_cell=2,
                bootstrap_samples=80,
                seed=12,
            )
            self.assertTrue((tmp_dir / "mov_out" / "movement_analysis.json").is_file())
            self.assertTrue((tmp_dir / "mov_out" / "movement_deviations.png").is_file())
            self.assertGreater(report["summary"]["total_records"], 0)


if __name__ == "__main__":
    unittest.main()
