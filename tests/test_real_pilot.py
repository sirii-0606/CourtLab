import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from shot_prototype.motion import (Detection, Sample, fill_single_sample_gaps, stroke_phases, swing_excursion,
                                   track_image_motion, track_people)
from shot_prototype.real import (RealExtractor, Tracking, active_hitter_tracks, dino_features, foreground_detections, mesh_frame,
                                 mesh_silhouette, motion_hitter_tracks, needs_tiled_detection)


class RealPilotTest(unittest.TestCase):
    def test_association_retains_identity_across_one_missed_detection(self):
        def detection(x):
            return Detection(np.array([x, 30, x + 20, 90]), 0.9)

        tracks = track_people([
            [detection(30), detection(80)],
            [detection(78)],
            [detection(76), detection(33)],
        ])
        self.assertEqual([list(track) for track in tracks], [[0, 1, 2], [0, 2]])
        self.assertEqual(tracks[1][2].box[0], 33)
        self.assertEqual(dict(fill_single_sample_gaps(tracks[1]))[1][0], 31.5)

    def test_two_fragments_with_consistent_scale_are_joined_across_four_missing_samples(self):
        start = Detection(np.array([30., 22., 43., 53.]), .8)
        end = Detection(np.array([55., 24., 70., 55.]), .8)
        frames = [[start], [], [], [], [], [end]]
        self.assertEqual(len(track_people(frames)), 2)
        tracks = track_people(frames, max_gap=5)
        self.assertEqual(len(tracks), 1)
        boxes = dict(fill_single_sample_gaps(tracks[0], max_missing=4))
        np.testing.assert_allclose(boxes[2], [40, 22.8, 53.8, 53.8])

    def test_contact_uses_ordered_torso_relative_motion(self):
        samples = [Sample(3 * i, None) for i in range(9)]
        poses = {}
        for index, displacement in enumerate([0, 0, 0.01, 0.05, 0.30, 1.20, 1.30, 1.32, 1.33]):
            joints = np.zeros((70, 3))
            joints[[5, 6], 1] = 1
            joints[41, 0] = displacement
            joints[:, 0] += index * 100  # Camera-frame translation alone contributes no speed.
            poses[index] = {"pred_keypoints_3d": joints}
        phases, speed, hands = stroke_phases(poses, samples, 30.0)
        self.assertEqual(len(set(phases)), 4)
        self.assertEqual(tuple(sorted(phases)), phases)
        self.assertIn(phases[2], (4, 5))
        self.assertGreater(speed, 0)
        np.testing.assert_allclose(hands[:, 0], 0)

    def test_static_detection_is_not_a_hitter_candidate(self):
        samples = []
        for index in range(6):
            image = np.zeros((64, 64, 3), np.uint8)
            image[5:20, 5 + index:15 + index] = 255
            samples.append(Sample(index, image))
        active = {index: Detection(np.array([0, 0, 24, 26]), 0.8) for index in range(6)}
        static = {index: Detection(np.array([32, 32, 64, 64]), 0.9) for index in range(6)}
        self.assertEqual(active_hitter_tracks([static, active], samples), [1])

    def test_wide_frame_searches_for_another_hitter_when_one_small_track_survives(self):
        samples = [Sample(index, np.zeros((144, 256, 3), np.uint8)) for index in range(6)]
        small = {index: Detection(np.array([30, 20, 43, 42]), 0.8) for index in range(6)}
        large = {index: Detection(np.array([75, 50, 106, 132]), 0.9) for index in range(6)}
        self.assertTrue(needs_tiled_detection([small], samples))
        self.assertFalse(needs_tiled_detection([large], samples))
        self.assertFalse(needs_tiled_detection([small, large], samples))

    def test_camera_pan_does_not_make_a_stationary_person_the_hitter(self):
        rng = np.random.default_rng(4)
        scene = rng.integers(30, 160, (96, 144, 3), dtype=np.uint8)
        player = rng.integers(110, 255, (21, 12, 3), dtype=np.uint8)
        samples, bystander, hitter = [], {}, {}
        for index in range(10):
            left = 10 + 2 * index
            frame = scene.copy()
            frame[16:37, left:left + 12] = player
            frame = np.roll(frame, index, axis=1)
            samples.append(Sample(index, frame))
            bystander[index] = Detection(np.array([83 + index, 51, 112 + index, 86]), .95)
            hitter[index] = Detection(np.array([left + index, 16, left + index + 12, 37]), .75)
        self.assertEqual(list(motion_hitter_tracks([bystander, hitter], samples)), [1])

    def test_legacy_real_cache_identity_still_uses_version_three(self):
        legacy = RealExtractor(tracking="legacy")
        self.assertEqual(legacy.version, 3)
        self.assertNotIn("tracking", legacy.settings)
        self.assertEqual(RealExtractor(tracking="motion").version, 4)
        self.assertEqual(RealExtractor(tracking="stroke_v5").version, 5)
        self.assertEqual(RealExtractor().version, 6)

    def test_optical_flow_across_four_missing_samples(self):
        samples = [Sample(index, np.zeros((64, 64, 3), np.uint8)) for index in range(6)]
        detection = Detection(np.array([8, 8, 26, 26]), .8)
        track = {0: detection, 5: detection}
        flow = np.zeros((64, 64, 2), dtype=np.float32)
        flow[8:26, 8:26, 0] = 2
        with patch("shot_prototype.motion.cv2.calcOpticalFlowFarneback", side_effect=lambda *_: flow.copy()):
            self.assertEqual(track_image_motion([track], samples, max_missing=1), [0.0])
            self.assertEqual(track_image_motion([track], samples, max_missing=4), [2.0])

    def test_sam_dropped_prediction_keeps_the_remaining_track_identity(self):
        samples = [Sample(index, np.zeros((64, 64, 3), np.uint8)) for index in range(8)]
        boxes = np.array([[0, 4, 20, 42], [32, 4, 56, 48]])
        tracks = [{index: Detection(box, .9) for index in range(8)} for box in boxes]
        tracking = Tracking(samples, 30., tracks, {0: .8, 1: .7}, {0: .8, 1: .7}, False, False)
        extractor = RealExtractor()
        sam = Mock()
        joints = np.zeros((70, 3))
        joints[[5, 6], 1] = 1
        sam.process_one_image.return_value = [{"bbox": boxes[1], "pred_keypoints_3d": joints,
                                               "body_pose_params": np.zeros(4)}]
        extractor.__dict__["sam"] = sam
        with patch("shot_prototype.real.stroke_phases", return_value=((0, 2, 4, 7), 1., np.zeros(8))):
            analysis = extractor.analyze_tracking(tracking)
        np.testing.assert_array_equal(analysis.poses[0]["bbox"], boxes[1])

    def test_hitter_region_restricts_detection_and_restores_full_frame_coordinates(self):
        samples = [Sample(i, np.zeros((96, 144, 3), np.uint8)) for i in range(8)]
        detector = Mock()
        detector.detect_batch.return_value = [[Detection(np.array([2., 3., 20., 25.]), .9)] for _ in samples]
        extractor = RealExtractor()
        extractor.__dict__["detector"] = detector
        with patch("shot_prototype.real.sample_video", return_value=(samples, 30)):
            original, _, tracks, _ = extractor.detections("query.mp4", (.25, .5, 1., 1.))
        self.assertIs(original, samples)
        self.assertEqual(detector.detect_batch.call_args.args[0][0].shape, (48, 108, 3))
        np.testing.assert_allclose(tracks[0][0].box, [38, 51, 56, 73])

    def test_grouped_validation_ood_uses_training_only_and_excludes_self(self):
        from shot_prototype.model import validation_distances
        train = np.array([[1.0, 0.0], [0.8, 0.6], [0.8, -0.6]])
        accepted, threshold = validation_distances(train, np.array([[1., 0.], [-1., 0.]]), k=1)
        self.assertAlmostEqual(threshold, .2)
        self.assertEqual(accepted.tolist(), [True, False])

    def test_quality_operating_point_reduces_false_alarms_and_retains_negative_detections(self):
        from shot_prototype.model import select_not_good_threshold

        probability = np.array([.51, .71, .72, .73, .74, .75, .76, .77, .78, .80, .52, .65, .99, .96])
        labels = np.array([0] * 10 + [1, 1, 1, 0])
        accepted = np.array([True] * 13 + [False])
        threshold = select_not_good_threshold(probability, labels, accepted)
        self.assertEqual(threshold, .71)
        self.assertEqual(int((accepted & (labels == 0) & (probability >= threshold)).sum()), 9)
        self.assertEqual(int((accepted & (labels == 1) & (probability >= threshold)).sum()), 1)

    def test_foreground_crops_restore_coordinates_and_clip_padding(self):
        frame = np.zeros((100, 160, 3), np.uint8)
        detector = Mock()
        detector.detect_batch.return_value = [[], [Detection(np.array([3., 22., 22., 68.]), .6)], []]
        existing = Detection(np.array([20., 16., 30., 37.]), .8)
        found, = foreground_detections(detector, [frame], [[existing]])
        self.assertIs(found[0], existing)
        np.testing.assert_array_equal(found[1].box, [40, 59, 59, 100])

    def test_prior_features_reused_only_when_the_proposal_cannot_change(self):
        extractor = RealExtractor(tracking="stroke_v5")
        vector = np.array([1., 2.])
        tracking = Tracking([], 30., [], {0: .8}, {0: .8}, False, False)
        with patch.object(extractor, "prepare_tracking", return_value=tracking), \
                patch.object(extractor, "analyze_tracking") as analyze, \
                patch.object(extractor, "encode_analysis") as encode:
            self.assertIs(extractor.extract_with_prior("query.mp4", vector), vector)
            analyze.assert_not_called()
            tracking.foreground_search = True
            extractor.extract_with_prior("query.mp4", vector)
            analyze.assert_called_once_with(tracking)
            encode.assert_called_once_with(analyze.return_value)

    def test_coherent_arm_excursion_outweighs_single_pose_jump(self):
        samples = [Sample(index, None) for index in range(13)]

        def pose_series(displacements):
            poses = {}
            for index, displacement in enumerate(displacements):
                joints = np.zeros((70, 3))
                joints[[5, 6], 1] = 1
                joints[41, 0] = displacement
                poses[index] = {"pred_keypoints_3d": joints}
            return poses

        stroke = pose_series(np.linspace(-1, 1, 13))
        glitch = pose_series([0] * 6 + [2] + [0] * 6)
        self.assertGreater(swing_excursion(stroke, samples, 6, 30), swing_excursion(glitch, samples, 6, 30))

    def test_projected_wrist_motion_supports_the_contact_estimate(self):
        samples = [Sample(3 * index, None) for index in range(13)]
        # An early depth-only jump competes with the later swing visible in the image.
        depth = [0, 0, 0, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4]
        lateral = [0, 0, 0, 0, 0, 0, 0, 0.2, 1.2, 1.8, 1.85, 1.85, 1.85]
        poses = {}
        for index, (z, x) in enumerate(zip(depth, lateral, strict=True)):
            joints = np.zeros((70, 3))
            joints[[5, 6], 1] = 1
            joints[41, [0, 2]] = x, z
            poses[index] = {"pred_keypoints_3d": joints, "pred_keypoints_2d": joints[:, :2]}
        phases, _, _ = stroke_phases(poses, samples, 30.0)
        self.assertIn(phases[2], (7, 8, 9))

    def test_dino_midlayer_excludes_cls_and_register_tokens(self):
        # CLS + two register tokens + a 4 x 4 grid of ordered patch tokens.
        patches = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)
        middle = torch.cat((torch.full((1, 3, 1), -999.0), patches), dim=1)
        final = torch.full((1, 19, 1), 42.0)
        spatial, semantic = dino_features(
            (None, middle), final, torch.zeros((1, 3, 64, 64)),
            patch_size=16, register_count=2, middle_layer=1,
        )
        np.testing.assert_allclose(spatial[0, :, :, 0], [[2.5, 4.5], [10.5, 12.5]])
        np.testing.assert_allclose(semantic, [[42]])

    def test_mesh_projection_renders_only_visible_triangles(self):
        frame = np.zeros((64, 64, 3), np.uint8)
        overlay = mesh_frame(frame, {
            "pred_vertices": np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, -5]]),
            "pred_cam_t": np.array([0, 0, 1]),
            "focal_length": 20,
        }, np.array([[0, 1, 2], [0, 1, 3]]))
        self.assertFalse(frame.any())
        self.assertTrue(overlay[32, 32].any())
        self.assertTrue(overlay[32, 42].any())
        self.assertFalse(overlay[10, 10].any())

    def test_dino_features_return_maps_preserves_vectors_and_patch_norms(self):
        patches = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)
        middle = torch.cat((torch.full((1, 3, 1), -999.0), patches), dim=1)
        final = torch.full((1, 19, 1), 42.0)
        spatial_base, semantic_base = dino_features(
            (None, middle), final, torch.zeros((1, 3, 64, 64)),
            patch_size=16, register_count=2, middle_layer=1,
        )
        spatial_map, semantic_map, norms = dino_features(
            (None, middle), final, torch.zeros((1, 3, 64, 64)),
            patch_size=16, register_count=2, middle_layer=1, return_maps=True,
        )
        np.testing.assert_allclose(spatial_map, spatial_base)
        np.testing.assert_allclose(semantic_map, semantic_base)
        self.assertEqual(norms.shape, (1, 4, 4))
        np.testing.assert_allclose(norms[0], np.arange(16).reshape(4, 4))

    def test_mesh_silhouette_projects_mask_coverage_and_contours(self):
        coverage, polygons, mask_uri = mesh_silhouette((64, 64), {
            "pred_vertices": np.array([[0, 0, 0], [0.6, 0, 0], [0, 0.6, 0]]),
            "pred_cam_t": np.array([0, 0, 1]),
            "focal_length": 30,
        }, np.array([[0, 1, 2]]))
        self.assertGreater(coverage, 0.0)
        self.assertTrue(len(polygons) >= 1)
        self.assertTrue(mask_uri.startswith("data:image/png;base64,"))

    def test_telemetry_capture_exposes_real_outputs_and_unavailable_flags(self):
        samples = [Sample(index * 3, np.full((64, 64, 3), 80 + index, np.uint8)) for index in range(8)]
        box = np.array([12.0, 10.0, 44.0, 56.0])
        joints = np.zeros((70, 3), dtype=np.float32)
        joints[[5, 6], 1] = 1.0
        joints[41, 0] = 0.5
        kpts_2d = np.full((70, 2), 30.0, dtype=np.float32)
        verts = np.array([[0, 0, 0], [0.4, 0, 0], [0, 0.4, 0]], dtype=np.float32)
        poses = {i: {
            "bbox": box, "pred_keypoints_3d": joints, "pred_keypoints_2d": kpts_2d,
            "pred_vertices": verts, "pred_cam_t": np.array([0, 0, 1], np.float32), "focal_length": 30.0,
        } for i in range(8)}
        from shot_prototype.real import Analysis

        analysis = Analysis(samples, 30.0, poses, (0, 2, 4, 6), np.ones((4, 8), np.float32),
                            2.5, None, [], False, 1.2, 0.8, False, 0, [{i: Detection(box, .9) for i in range(8)}],
                            {i: np.array([0.4, 1.5], np.float32) for i in range(8)})
        extractor = RealExtractor()
        extractor.collect_telemetry = True
        sam = Mock()
        sam.faces = np.array([[0, 1, 2]])
        extractor.__dict__["sam"] = sam
        model = Mock()
        model.config.num_hidden_layers = 2
        extractor.__dict__["dino"] = (Mock(), model)
        with patch("shot_prototype.real.encode_dino", side_effect=lambda p, m, c, return_maps=False: (
            np.ones((len(c), 2, 2, 4), np.float32),
            np.arange(1, len(c) * 4 + 1, dtype=np.float32).reshape(len(c), 4),
            *((np.ones((len(c), 2, 2), np.float32),) if return_maps else ()),
        )):
            shot = extractor.encode_analysis(analysis)
        t = extractor.last_telemetry
        self.assertEqual(len(t["frames"]), 8)
        self.assertEqual(len(t["dinov3_similarity"]["matrix"]), 8)
        self.assertTrue(t["availability"]["sam_human_mesh"])
        self.assertFalse(t["availability"]["court_homography"])
        self.assertEqual(t["court"]["detected"], False)
        self.assertEqual(t["court"]["locked_frames"], 0)
        self.assertEqual(t["court"]["total_frames"], 8)
        self.assertFalse(t["availability"]["sam_racket_ball_court_masks"])
        self.assertTrue(t["frames"][0]["pose_mhr70"]["keypoints_2d"])
        self.assertEqual(shot.semantic.shape, (4, 4))

    def test_court_homography_recovers_itf_coordinates_and_rejects_noise(self):
        import cv2
        from shot_prototype.court import (
            ITF_LINE_SEGMENTS_M,
            estimate_court_homography,
            project_image_point_to_court,
        )

        src_court = np.array([[0.0, 0.0], [10.97, 0.0], [10.97, 23.77], [0.0, 23.77]], dtype=np.float32)
        dst_img = np.array([[220.0, 110.0], [420.0, 110.0], [560.0, 390.0], [80.0, 390.0]], dtype=np.float32)
        h_true = cv2.getPerspectiveTransform(src_court, dst_img)
        bgr = np.full((460, 640, 3), (38, 92, 42), dtype=np.uint8)
        segs = cv2.perspectiveTransform(np.array(ITF_LINE_SEGMENTS_M, dtype=np.float32).reshape(-1, 1, 2), h_true)
        segs = segs.reshape(len(ITF_LINE_SEGMENTS_M), 2, 2)
        for p1, p2 in segs:
            cv2.line(bgr, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), (245, 245, 245), 3)

        fit = estimate_court_homography(bgr)
        self.assertIsNotNone(fit)
        self.assertGreaterEqual(fit.lines_hit, 6)
        player_m = np.array([[[5.485, 21.0]]], dtype=np.float32)
        player_px = cv2.perspectiveTransform(player_m, h_true)[0, 0]
        recovered = project_image_point_to_court(np.linalg.inv(fit.homography), player_px)
        self.assertIsNotNone(recovered)
        self.assertAlmostEqual(recovered[0], 5.485, delta=0.35)
        self.assertAlmostEqual(recovered[1], 21.0, delta=0.55)

        rng = np.random.default_rng(7)
        noisy = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        self.assertIsNone(estimate_court_homography(noisy))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA runtime required")
    def test_projection_head_trains_on_cuda_and_returns_cpu_bundle(self):
        from shot_prototype.model import fit_projector, project

        features = np.random.default_rng(42).normal(size=(12, 8)).astype(np.float32)
        labels = np.repeat([0, 1], 6)
        pipeline = fit_projector(features, labels, epochs=2, seed=42, device="cuda")
        self.assertEqual(next(pipeline[-1].parameters()).device.type, "cpu")
        embeddings = project(pipeline, features)
        self.assertEqual(embeddings.shape, (12, 128))
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
