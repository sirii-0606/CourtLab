import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import joblib
import numpy as np

from shot_prototype.__main__ import main
from shot_prototype.annotator import rubric_label
from shot_prototype.extractor import ExtractionError, MockExtractor


def video(path, label, variation):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (32, 32))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the test MP4")
    for phase in range(8):
        color = (25, 85, 200) if label == "good" else (200, 85, 25)
        frame = np.full((32, 32, 3), color, dtype=np.uint8)
        cv2.circle(frame, (6 + phase * 2, 6 + variation), 4, (235, 230, 40), -1)
        writer.write(frame)
    writer.release()


def manifest(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PipelineTest(unittest.TestCase):
    def cli(self, *args, code=0):
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["shot_prototype", *map(str, args)]):
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                result = main()
        self.assertEqual(result, code, errors.getvalue())
        return errors.getvalue() if code else json.loads(output.getvalue())

    def test_mock_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            training = []
            for group in range(6):
                for label in ("good", "not_good"):
                    clip_id = f"{group}_{label}"
                    path = root / f"{clip_id}.mp4"
                    video(path, label, group)
                    training.append({"clip_id": clip_id, "path": path.name, "label": label,
                                     "group": f"match-{group}"})
            query = root / "an arbitrary filename.mp4"
            reference = root / "verified reference.mp4"
            video(query, "good", 9)
            reference.write_bytes(query.read_bytes() + b"fixture metadata")
            unclear = root / "missing.mp4"
            train, held_out = root / "train.jsonl", root / "test.jsonl"
            manifest(train, training)
            test_rows = [{"clip_id": "query", "path": query.name, "group": "new-session",
                          "label": "good", "camera": "phone"},
                         {"clip_id": "missing", "path": unclear.name, "group": "new-match",
                          "camera": "broadcast"}]
            manifest(held_out, test_rows)
            bundle = root / "space.joblib"
            cache = root / "raw-features"
            report = root / "cache.json"
            self.cli("extract", query, "--backend", "mock", "--output", root / "features.npz")
            with np.load(root / "features.npz") as features:
                self.assertEqual(set(features.files), {"body", "spatial", "semantic"})
                self.assertTrue(all(array.shape[0] == 4 for array in features.values()))
            manifest(train, [{**row, "label": None} for row in training])
            self.assertEqual(self.cli("cache-features", "--manifest", train, "--held-out", held_out,
                                      "--backend", "mock", "--feature-cache", cache, "--output", report)
                             ["cached"], len(training))
            manifest(train, training)
            self.assertFalse(self.cli("check-data", "--manifest", train, "--min-training-clips", 13)
                             ["training"]["training_ready"])
            paired = [dict(row) for row in training]
            paired[0]["stroke_id"] = paired[2]["stroke_id"] = "same-stroke"
            manifest(train, paired)
            preflight = self.cli("check-data", "--manifest", train, "--min-training-clips", 12)["training"]
            self.assertEqual(preflight["usable_labeled"], 12)
            self.assertEqual(preflight["distinct_labeled_strokes"], 11)
            self.assertFalse(preflight["training_ready"])
            manifest(train, training)
            original_extract = MockExtractor.extract

            def fail_first_clip(extractor, path):
                if path.stem == training[0]["clip_id"]:
                    raise ExtractionError("simulated unreadable stroke")
                return original_extract(extractor, path)

            with patch.object(MockExtractor, "extract", fail_first_clip):
                self.assertIn("extracted 11 with 1 failures", self.cli(
                    "train", "--manifest", train, "--held-out", held_out, "--bundle", bundle,
                    "--backend", "mock", "--min-training-clips", len(training), code=2,
                ))
            self.assertFalse(bundle.exists())
            with patch("shot_prototype.extractor.MockExtractor.extract", side_effect=AssertionError("cache miss")):
                outcome = self.cli("train", "--manifest", train, "--held-out", held_out, "--bundle", bundle,
                                   "--backend", "mock", "--epochs", 4, "--feature-cache", cache,
                                   "--min-training-clips", len(training))
            self.assertEqual(outcome["training_count"], len(training))
            state = joblib.load(bundle)
            self.assertEqual(state["format"], 2)
            self.assertEqual(state["reference_embeddings"].shape, (len(training), 128))
            self.assertNotIn("index", state)
            before_path = root / "before"
            self.cli("evaluate", "--manifest", held_out, "--bundle", bundle, "--output", before_path)
            before = json.loads((before_path / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(before["summary"]["count"], 2)
            self.assertEqual(before["clips"][1]["status"], "extraction_failure")
            self.assertEqual(before["by_group"]["new-match"]["extraction_failures"], 1)
            self.assertIsNone(before["summary"]["by_label"]["not_good"]["recall_including_rejected"])
            initial = self.cli("place", query, "--bundle", bundle, "--output", root / "query")
            placement = json.loads((root / "query" / "placement.json").read_text(encoding="utf-8"))
            self.assertEqual(len(placement["embedding"]), 128)
            self.assertAlmostEqual(np.linalg.norm(placement["embedding"]), 1.0, places=6)
            self.assertAlmostEqual(sum(initial["class_probabilities"].values()), 1.0)
            self.assertEqual(set(initial["centroid_cosine_similarities"]), {"good", "not_good"})
            self.assertIn(initial["region"], {"GOOD_SHOT", "NOT_GOOD_SHOT", "OUT_OF_DISTRIBUTION"})
            self.assertEqual(initial["region"] == "OUT_OF_DISTRIBUTION",
                             initial["ood_distance"] > initial["ood_threshold"])
            self.assertEqual(len(initial["neighbors"]), 5)
            self.assertTrue(all(-1 <= row["cosine"] <= 1 for row in initial["neighbors"]))
            self.assertTrue(Path(initial["plot"]).is_file())
            # A process that died before updating the gallery can leave this
            # file behind. Only an active OS lock should block promotion.
            bundle.with_suffix(".joblib.promoted.lock").touch()
            self.cli("promote", reference, "--clip-id", "verified", "--verified-label", "good",
                     "--bundle", bundle)
            updated = self.cli("place", query, "--bundle", bundle, "--output", root / "query")
            self.assertEqual(updated["neighbors"][0]["clip_id"], "verified")
            self.assertEqual(updated["neighbors"][0]["source"], "promoted")
            keys = set(initial) - {"neighbors"}
            self.assertEqual({key: initial[key] for key in keys}, {key: updated[key] for key in keys})
            # Evaluating again writes the same outputs at the same destinations.
            self.cli("evaluate", "--manifest", held_out, "--bundle", bundle, "--output", before_path)
            after = json.loads((before_path / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(before, after)
            manifest(held_out, test_rows[:1])
            self.assertEqual(self.cli("evaluate", "--manifest", held_out, "--bundle", bundle,
                                      "--output", root / "smaller")["count"], 1)
            manifest(held_out, [{**test_rows[0], "group": training[0]["group"]}])
            self.assertIn("overlap", self.cli("cache-features", "--manifest", train, "--held-out", held_out,
                                              "--backend", "mock", "--feature-cache", cache, "--output", report,
                                              code=2))
            self.assertIn("overlap", self.cli("evaluate", "--manifest", held_out, "--bundle", bundle,
                                              "--output", root / "rejected", code=2))
            manifest(held_out, [{**test_rows[0], "path": training[0]["path"]}])
            self.assertIn("sha256", self.cli("evaluate", "--manifest", held_out, "--bundle", bundle,
                                             "--output", root / "rejected", code=2))
            for error in (cv2.error("Decode failed"), OSError("Read failed")):
                with patch("shot_prototype.space.ShotSpacePlacer.score", side_effect=error):
                    result = self.cli("place", query, "--bundle", bundle, "--output", root / "failed")
                self.assertEqual(result["status"], "extraction_failure")
                self.assertTrue((root / "failed" / "placement.json").is_file())

    def test_legacy_flat_reference_payload_needs_no_faiss(self):
        from struct import pack
        from shot_prototype.space import reference_embeddings

        matrix = np.eye(3, 128, dtype="<f4")
        header = pack("<4siqqq?iQ", b"IxFI", 128, 3, 1 << 20, 1 << 20, True, 0, matrix.size)
        payload = np.frombuffer(header + matrix.tobytes(), dtype=np.uint8)
        state = {"format": 1, "references": [{}, {}, {}], "index": payload}
        np.testing.assert_array_equal(reference_embeddings(state), matrix)
        with self.assertRaisesRegex(ValueError, "legacy"):
            reference_embeddings({**state, "index": payload[:-4]})

    def test_rubric(self):
        self.assertEqual(rubric_label("sound", "failure"), "good")
        self.assertEqual(rubric_label("faulty", "success"), "not_good")
        self.assertEqual(rubric_label("borderline", "success"), "good")
        self.assertEqual(rubric_label("borderline", "failure"), "not_good")
        self.assertEqual(rubric_label("borderline", "unknown"), "skip")

    def test_calibration_keeps_both_regions_reachable_with_imbalanced_folds(self):
        from shot_prototype.model import fit_margin_calibrator

        labels = np.array([0] * 5 + [1] * 15)
        folds = np.where(labels == 1, 0.05, -0.05).reshape(-1, 1)
        test_margins = np.array([[-0.5], [0.0], [0.5]])
        for margins in (folds, -folds):
            calibrator = fit_margin_calibrator(margins, labels, seed=42)
            scores = calibrator.predict_proba(test_margins)[:, 1]
            self.assertLess(scores[0], 0.5)
            self.assertEqual(scores[1], 0.5)
            self.assertGreater(scores[2], 0.5)

    def test_focused_review_and_correction_preserve_other_decisions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clips, reviews = root / "train.jsonl", root / "reviews.json"
            manifest(clips, [{"clip_id": key, "path": f"{key}.mp4", "group": group}
                             for key, group in (("a", "court"), ("b", "court"), ("c", "broadcast"))])
            sound = {"label": "good", "mechanics": "sound", "outcome": "unknown"}
            reviews.write_text(json.dumps({"a": sound}), encoding="utf-8")
            args = ("annotate", "--manifest", clips, "--output", reviews)
            with patch("shot_prototype.annotator.review", return_value=sound) as review:
                self.cli(*args, "--group", "court")
            self.assertEqual([call.args[0].clip_id for call in review.call_args_list], ["b"])
            faulty = {"label": "not_good", "mechanics": "faulty", "outcome": "unknown"}
            with patch("shot_prototype.annotator.review", side_effect=[faulty, None]) as review:
                self.cli(*args, "--revisit", "a", "--revisit", "b")
            self.assertEqual([call.args[2] for call in review.call_args_list], [sound, sound])
            self.assertEqual(json.loads(reviews.read_text(encoding="utf-8")), {"a": faulty, "b": sound})


if __name__ == "__main__":
    unittest.main()
