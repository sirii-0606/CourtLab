"""Core unit tests for PitchLab schemas, sync, strict causality, leakage, and missing modalities."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from cricketlab.annotation import export_cvat_tasks, inter_rater_agreement, load_rubric, record_coach_review
from cricketlab.detection import ObjectDetection, RealCricketDetector
from cricketlab.features import CricketFeatureExtractor, ExtractionError, slice_precontact_steps
from cricketlab.ingest import generate_synthetic_cricket_dataset, ingest_action, write_synthetic_action_videos
from cricketlab.video_analysis import analyze_video_clip
from cricketlab.inference import CricketPredictor
from cricketlab.model import CricketMultiTaskNet
from cricketlab.schemas import ActionRecord, QualityGrade
from cricketlab.splits import assert_player_disjoint_splits, check_dataset_readiness
from cricketlab.storage import export_json_schemas, read_actions
from cricketlab.sync import align_action_timeline, check_sync_quality
from cricketlab.training import training_ood_threshold


class TestSchemasAndGovernance(unittest.TestCase):
    def test_rubric_and_schema_export(self):
        rubric = load_rubric()
        self.assertEqual(rubric["rubric_version"], "1.0")
        self.assertEqual(rubric["horizons_ms"], [500, 300, 200, 100])
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_json_schemas(tmp)
            self.assertEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(p.is_file())

    def test_invalid_action_rejected(self):
        with self.assertRaises(Exception):
            ActionRecord.model_validate({"action_id": "BAD_1", "player": {"player_id": "P1"}, "session_id": "S1", "cameras": {}})

    def test_inter_rater_kappa_and_audit(self):
        res = inter_rater_agreement([0, 1, 2, 2, 1, 0], [0, 1, 2, 1, 1, 0], ordinal=True)
        self.assertEqual(res["pairs"], 6)
        self.assertGreater(res["kappa"], 0.85)
        with tempfile.TemporaryDirectory() as tmp:
            audit_file = Path(tmp) / "review_audit.jsonl"
            entry = record_coach_review(
                audit_file,
                action_id="BAT_001",
                reviewer_id="coach_a",
                original_labels={"technique_overall": 1},
                updated_labels={"technique_overall": 2},
                rationale="Good head position over off stump.",
            )
            self.assertTrue(entry.disagreement)
            self.assertEqual(entry.status.value, "adjudicated")
            self.assertTrue(audit_file.is_file())


class TestSyncAndStrictCausality(unittest.TestCase):
    def test_unknown_contact_never_scores_full_clip(self):
        predictor = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            front, side, _ = write_synthetic_action_videos(
                tmp, action_id="NO_IMPACT", technique_level=2, contact_class="clean", shot_type="cover_drive"
            )
            kwargs = dict(action_id="NO_IMPACT", front_video=front, side_video=side)
            action = ingest_action(player_id="P01", session_id="S01", **kwargs)
            with self.assertRaisesRegex(ExtractionError, "contact time"):
                CricketPredictor.analyze_action(predictor, action)
            predictor.extractor.extract.assert_not_called()
            beyond_clip = ingest_action(player_id="P01", session_id="S01", contact_ms=99999, **kwargs)
            with self.assertRaisesRegex(ExtractionError, "inside the recorded clip"):
                slice_precontact_steps(beyond_clip)
            for estimate in (None, float("nan"), RuntimeError("scout failed")):
                with self.subTest(estimate=estimate), patch(
                    "cricketlab.video_analysis.estimate_contact_ms", side_effect=[estimate]
                ):
                    with self.assertRaisesRegex(ExtractionError, "Could not locate impact"):
                        analyze_video_clip(predictor, **kwargs)
            predictor.analyze_action.assert_not_called()

    def test_sync_monotonicity_and_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            front, side, contact_ms = write_synthetic_action_videos(
                tmp, action_id="SYNC_1", technique_level=2, contact_class="clean", shot_type="cover_drive", offset_ms=14.0
            )
            action = ingest_action(
                action_id="SYNC_1",
                player_id="P01",
                session_id="S01",
                front_video=front,
                side_video=side,
                offset_ms=14.0,
                uncertainty_ms=5.0,
                contact_ms=contact_ms,
            )
            steps = align_action_timeline(action, sample_fps=30.0)
            self.assertGreater(len(steps), 10)
            ts = [s.timestamp_ms for s in steps]
            self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])))
            report = check_sync_quality(action)
            self.assertTrue(report["sync_ok"])

            # High sync uncertainty must trigger explicit warning
            noisy = action.model_copy(
                update={"synchronization": action.synchronization.model_copy(update={"uncertainty_ms": 65.0})}
            )
            self.assertFalse(check_sync_quality(noisy)["sync_ok"])

    def test_precontact_slicer_never_includes_contact_or_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            front, side, contact_ms = write_synthetic_action_videos(
                tmp, action_id="CAUSAL_1", technique_level=2, contact_class="clean", shot_type="straight_drive"
            )
            action = ingest_action(
                action_id="CAUSAL_1",
                player_id="P01",
                session_id="S01",
                front_video=front,
                side_video=side,
                contact_ms=contact_ms,
            )
            for horizon in (500, 300, 200, 100):
                steps, lead = slice_precontact_steps(action, horizon_ms=horizon, include_post_contact=False)
                self.assertGreater(len(steps), 0)
                self.assertGreaterEqual(lead, horizon)
                for s in steps:
                    self.assertLess(s.timestamp_ms, contact_ms)
                    self.assertLess(s.timestamp_ms, contact_ms - horizon)
                    if s.front_time_ms is not None:
                        self.assertLess(s.front_time_ms, contact_ms - horizon)
                    if s.side_time_ms is not None:
                        self.assertLess(s.side_time_ms, contact_ms - horizon)

    def test_bit_for_bit_causality_under_future_frame_corruption(self):
        """Perturbing every video frame at or after t_cutoff must leave pre-contact features bit-for-bit identical."""
        from cricketlab.ingest import _render_cricket_frame

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fps, n_frames, w, h = 30.0, 48, 320, 240
            contact_ms = 1000.0  # 800 ms cutoff coincides exactly with frame 24
            cutoff_ms = contact_ms - 200.0

            # Generate identical raw frames; encode with intra-only MJPG so future frames
            # cannot affect earlier frames via inter-frame codec compression.
            rng_noise = np.random.default_rng(123)
            orig_paths, corrupt_paths = {}, {}
            for view in ("front", "side"):
                rng_v = np.random.default_rng(55 if view == "front" else 88)
                raw_frames = [
                    _render_cricket_frame(
                        view=view,
                        width=w,
                        height=h,
                        t_norm=idx / max(n_frames - 1, 1),
                        technique_level=2,
                        contact_class="clean",
                        shot_type="cover_drive",
                        rng=rng_v,
                    )
                    for idx in range(n_frames)
                ]
                orig_p = tmp_dir / f"orig_{view}.avi"
                corr_p = tmp_dir / f"corr_{view}.avi"
                w_orig = cv2.VideoWriter(str(orig_p), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                w_corr = cv2.VideoWriter(str(corr_p), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                for idx, frm in enumerate(raw_frames):
                    t_ms = idx * (1000.0 / fps)
                    w_orig.write(frm)
                    if t_ms >= cutoff_ms:
                        w_corr.write(rng_noise.integers(0, 255, size=frm.shape, dtype=np.uint8))
                    else:
                        w_corr.write(frm)
                w_orig.release()
                w_corr.release()
                orig_paths[view] = orig_p
                corrupt_paths[view] = corr_p

            action_orig = ingest_action(
                action_id="CAUSAL_BIT",
                player_id="P01",
                session_id="S01",
                front_video=orig_paths["front"],
                side_video=orig_paths["side"],
                offset_ms=0.0,
                contact_ms=contact_ms,
            )
            action_corrupt = ingest_action(
                action_id="CAUSAL_BIT",
                player_id="P01",
                session_id="S01",
                front_video=corrupt_paths["front"],
                side_video=corrupt_paths["side"],
                offset_ms=0.0,
                contact_ms=contact_ms,
            )

            extractor = CricketFeatureExtractor(backend="mock", enable_dino=True, sample_fps=30.0)
            seq_a = extractor.extract(action_orig, horizon_ms=200, include_post_contact=False)
            seq_b = extractor.extract(action_corrupt, horizon_ms=200, include_post_contact=False)

            self.assertLess(seq_a.timestamps_ms[-1], cutoff_ms)
            np.testing.assert_array_equal(seq_a.timestamps_ms, seq_b.timestamps_ms)
            for mod_name in seq_a.modalities:
                np.testing.assert_allclose(seq_a.modalities[mod_name], seq_b.modalities[mod_name], atol=0.0, rtol=0.0)
                np.testing.assert_allclose(seq_a.masks[mod_name], seq_b.masks[mod_name], atol=0.0, rtol=0.0)

    def test_temporal_encoders_strictly_causal_at_tensor_level(self):
        """Mutating future timesteps t+1..T-1 must produce zero change at timestep t for TCN, GRU, and Transformer."""
        dims = {"front_pose": 24, "side_pose": 24, "context": 8}
        torch.manual_seed(7)
        for encoder_name in ("pooled_mlp", "tcn", "gru", "transformer"):
            net = CricketMultiTaskNet(dims, hidden_dim=32, temporal_encoder=encoder_name, fusion_mode="gated")
            net.eval()
            mods_a = {k: torch.randn(1, 12, d) for k, d in dims.items()}
            masks_a = {k: torch.ones(1, 12) for k in dims}
            mods_b = {k: v.clone() for k, v in mods_a.items()}
            for k in dims:
                mods_b[k][:, 6:, :] += 50.0  # massive perturbation to future steps [6..11]

            with torch.inference_mode():
                out_a = net(mods_a, masks_a)
                out_b = net(mods_b, masks_a)

            diff_tech = float((out_a["technique_logits"][:, :6] - out_b["technique_logits"][:, :6]).abs().max())
            diff_contact = float((out_a["contact_logits"][:, :6] - out_b["contact_logits"][:, :6]).abs().max())
            self.assertLess(diff_tech, 1e-6, f"Future leak in {encoder_name} technique_logits: {diff_tech}")
            self.assertLess(diff_contact, 1e-6, f"Future leak in {encoder_name} contact_logits: {diff_contact}")


class TestSplitLeakageAndMissingModalities(unittest.TestCase):
    def test_player_and_checksum_leakage_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_synthetic_cricket_dataset(tmp, num_players=6, actions_per_player=2, seed=11)
            train = read_actions(summary["manifests"]["train"])
            val = read_actions(summary["manifests"]["validation"])
            test = read_actions(summary["manifests"]["test"])

            readiness = check_dataset_readiness(train, val, test, ood_k=2, min_training_actions=4)
            self.assertTrue(readiness["training_ready"], readiness["blockers"])

            # Leak one player from train into test
            leaked_test = list(test) + [train[0].model_copy(update={"action_id": "NEW_ID", "session_id": "NEW_S"})]
            with self.assertRaises(ValueError):
                assert_player_disjoint_splits({"train": train, "validation": val, "test": leaked_test})

            # CVAT export works cleanly
            cvat_path = export_cvat_tasks(train, Path(tmp) / "cvat_tasks.json")
            self.assertTrue(cvat_path.is_file())

    def test_missing_side_camera_sets_explicit_mask_and_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            front, _, contact_ms = write_synthetic_action_videos(
                tmp,
                action_id="SINGLE_VIEW",
                technique_level=1,
                contact_class="miscued",
                shot_type="cut",
                include_side=False,
            )
            action = ingest_action(
                action_id="SINGLE_VIEW",
                player_id="P99",
                session_id="S99",
                front_video=front,
                side_video=None,
                contact_ms=contact_ms,
            )
            extractor = CricketFeatureExtractor(backend="mock", enable_dino=False)
            seq = extractor.extract(action, horizon_ms=200, include_post_contact=False)
            self.assertEqual(seq.input_quality.side_view, QualityGrade.MISSING)
            self.assertIn("side_pose", seq.input_quality.missing_modalities)
            self.assertEqual(float(seq.masks["side_pose"].sum()), 0.0)
            self.assertGreater(float(seq.masks["front_pose"].mean()), 0.8)

    def test_dino_similarity_preserves_camera_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            front, side, contact = write_synthetic_action_videos(
                tmp, action_id="VISUAL", technique_level=1, contact_class="edge", shot_type="cut"
            )
            action = ingest_action(action_id="VISUAL", player_id="P10", session_id="S10",
                                   front_video=front, side_video=side, offset_ms=120, contact_ms=contact)
            extractor = CricketFeatureExtractor(backend="mock", enable_dino=True, max_prefix_frames=60)
            seq = extractor.extract(action, collect_telemetry=True)
            matrix = seq.telemetry["dinov3_similarity"]["side"]
            self.assertEqual(len(matrix), seq.num_steps)
            self.assertTrue(all(value is None for value in matrix[0]))
            first = int(np.flatnonzero(seq.masks["side_dino"])[0])
            self.assertGreater(first, 0)
            self.assertAlmostEqual(matrix[first][first], 1)
            frames = seq.telemetry["frames"]
            self.assertIsNone(frames[first]["side"]["dino"]["previous_cosine"])
            self.assertAlmostEqual(frames[first+1]["side"]["dino"]["previous_cosine"],
                                   matrix[first+1][first], delta=0.0001)
            self.assertFalse(any(f["timestamp_ms"] >= contact for f in frames))

    def test_bat_association_overrides_foreground_bowler_and_masks_gaps(self):
        bowler = ObjectDetection("batter", np.array([705, 319, 795, 589]), .98, (750, 454))
        striker = ObjectDetection("batter", np.array([580, 158, 670, 318]), .74, (625, 238))
        bat = ObjectDetection("bat", np.array([648, 205, 686, 235]), .8, (667, 220),
                              endpoints=((648, 205), (686, 235)))
        select = RealCricketDetector._select_batter
        self.assertIs(select([bowler, striker], bat, None), striker)
        self.assertIs(select([bowler, striker], bat, bowler.bbox_xyxy), striker)
        self.assertIs(select([bowler, striker], None, striker.bbox_xyxy), striker)
        self.assertIsNone(select([bowler], None, striker.bbox_xyxy))
        self.assertIsNone(select([bowler, striker], None, None))

    def test_real_detector_obb_geometry_and_multi_weight_validation(self):
        corners = np.array([[10.0, 20.0], [18.0, 20.0], [18.0, 60.0], [10.0, 60.0]], dtype=np.float32)
        angle, endpoints = RealCricketDetector._obb_axis(corners, np.array([10.0, 20.0, 18.0, 60.0], dtype=np.float32))
        self.assertAlmostEqual(angle, np.pi / 2.0, places=4)
        self.assertAlmostEqual(endpoints[0][0], 14.0, places=4)
        self.assertAlmostEqual(endpoints[0][1], 20.0, places=4)
        self.assertAlmostEqual(endpoints[1][1], 60.0, places=4)

        with self.assertRaises(FileNotFoundError):
            RealCricketDetector(yolo_weights="missing_bat.pt,missing_ball.pt")

    def test_ood_threshold_accounts_for_validation_shift(self):
        rng = np.random.default_rng(7)
        train = np.array([[1.0, 0.0, 0.0]] * 5 + [[0.0, 1.0, 0.0]] * 5, dtype=np.float32)
        train /= np.linalg.norm(train, axis=1, keepdims=True)
        train_only = training_ood_threshold(train, k=3, percentile=95.0)
        val_shifted = train[:6] + 0.35 * rng.standard_normal((6, 3)).astype(np.float32)
        val_shifted /= np.linalg.norm(val_shifted, axis=1, keepdims=True)
        with_val = training_ood_threshold(train, k=3, percentile=95.0, query_embeddings=val_shifted)
        self.assertGreater(with_val, train_only)


if __name__ == "__main__":
    unittest.main()
