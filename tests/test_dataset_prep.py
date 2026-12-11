import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from shot_prototype.artifacts import read_manifest, reviewed_manifest
from shot_prototype.dataset import assert_held_out, check_training, clip_reference
from shot_prototype.extractor import ShotFeatures
from shot_prototype.f3set import prepare_f3set
from shot_prototype.feature_cache import cached_features
from shot_prototype.nkust import CATEGORIES, LANDING_FIELDS, prepare_nkust


class DataPreparationTest(unittest.TestCase):
    def test_nkust_groups_the_pair_and_keeps_landing_evidence_unlabeled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with ZipFile(root / "source.zip", "w") as archive:
                for (court, stroke), (_, _, csv_name) in CATEGORIES.items():
                    archive.writestr(f"Release/{csv_name}", f"Index,{','.join(LANDING_FIELDS)}\n1,0.3,-0.2\n")
                    for view in ("Side-View", "Top-View"):
                        archive.writestr(f"Release/{court}/{stroke}/{view}/Fixture01.mp4",
                                         (court + stroke + view).encode())
            report = prepare_nkust(root / "source.zip", root / "out", per_category=1)
            clips = read_manifest(report["manifest"])
            self.assertEqual(report["paired_strokes"], 4)
            self.assertEqual(len(clips), 8)
            self.assertEqual(clips[0].stroke_id, clips[1].stroke_id)
            self.assertIsNone(clips[0].label)
            self.assertIn("baseline -0.2", clips[0].source_outcome)
            references = [clip_reference(clip) for clip in clips]
            self.assertFalse(check_training(references, 3)["training_ready"])
            with self.assertRaisesRegex(ValueError, "overlap.*group"):
                assert_held_out(references[1:], references[:1])

    def test_f3set_preserves_published_split_and_localizes_contact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key, match in (("train", "match-a"), ("val", "match-a"), ("test", "match-b")):
                rallies = [{
                    "video": f"{match}_0_40", "fps": 20, "near_name": "Player A",
                    "events": [
                        {"frame": f, "label": "near_ad_stroke_fh_gs_CC_-_in", "outcome": "in"} for f in (12, 26)
                    ],
                }]
                (root / f"{key}.json").write_text(json.dumps(rallies), encoding="utf-8")
                writer = cv2.VideoWriter(str(root / f"{match}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (32, 32))
                if not writer.isOpened():
                    self.fail("OpenCV could not create the test video")
                for frame in range(40):
                    writer.write(np.full((32, 32, 3), frame * (4 if match == "match-a" else 5), dtype=np.uint8))
                writer.release()
            report = prepare_f3set(root, root, root / "out")
            train = read_manifest(report["train"]["manifest"])
            test = read_manifest(report["test"]["manifest"])
            self.assertEqual(len(train), 2)  # Repeated development event is deduplicated.
            self.assertEqual(len(test), 2)
            self.assertEqual(train[0].contact_frame, 12)
            self.assertEqual(train[0].source_outcome, "in")
            self.assertIsNone(train[0].label)
            assert_held_out(map(clip_reference, test), list(map(clip_reference, train)))
            reviews = root / "reviews.json"
            reviews.write_text(json.dumps({test[0].clip_id: {"label": "not_good"}}), encoding="utf-8")
            self.assertEqual(reviewed_manifest(report["test"]["manifest"], reviews)[0].label, "not_good")

    def test_cache_reuses_raw_vectors_and_keys_on_settings(self):
        class Extractor:
            name, version = "test", 1
            settings = {"samples": 13}
            calls = 0

            def extract(self, path):
                self.calls += 1
                return ShotFeatures(*([np.ones((4, 1), dtype=np.float32)] * 3))

        with tempfile.TemporaryDirectory() as directory:
            extractor = Extractor()
            first = cached_features(extractor, "a.mp4", "digest", directory)
            second = cached_features(extractor, "different-name.mp4", "digest", directory)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(extractor.calls, 1)
            extractor.settings = {"samples": 17}
            cached_features(extractor, "a.mp4", "digest", directory)
            self.assertEqual(extractor.calls, 2)


if __name__ == "__main__":
    unittest.main()
