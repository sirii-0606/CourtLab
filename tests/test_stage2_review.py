"""Regression tests for blinded review ingestion and missing shot targets."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cricketlab.ingest import ingest_action, write_synthetic_action_videos
from cricketlab.schemas import ActionRecord, SHOT_TYPES
from cricketlab.training import _encode_targets
from scripts import build_stage2_research_dataset as builder


class ReviewChecks(unittest.TestCase):
    def test_existing_review_history_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder) / "review_audit.jsonl"
            audit.write_text("existing history")
            with self.assertRaises(FileExistsError):
                builder.build(Path(folder))
            self.assertEqual(audit.read_text(), "existing history")

    def test_invalid_and_disjoint_timing(self):
        a = {"contact_interval_ms": [600, 620]}
        for interval in ([621, 640], [float("nan"), 600], [600, 590]):
            with self.subTest(interval=interval):
                rec, reason = builder._build_consensus_action(
                    None, Path("."), a, {"contact_interval_ms": interval})
                self.assertIsNone(rec)
                self.assertIn("interval", reason)

    def test_unknown_shot_does_not_become_other_or_reviewer_a(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(builder, "ROOT", Path(folder)):
            root = Path(folder)
            front, _, _ = write_synthetic_action_videos(
                root, action_id="action", technique_level=2, contact_class="clean",
                shot_type="cut", fps=30, seed=14)
            action = ingest_action(action_id="action", player_id="p", session_id="s",
                                   front_video=front, base_dir=root)
            base = {"technique_overall": 2, "contact_interval_ms": [600.08, 640]}
            for left, right, expected in [("cut", "cover_drive", "unknown"),
                                          ("cover_drive", "cut", "unknown"),
                                          (None, None, "unknown"), ("other", "other", "other")]:
                a = {**base, "shot_type": left}
                b = {**base, "shot_type": right, "contact_interval_ms": [640, 680]}
                rec, reason = builder._build_consensus_action(action, root, a, b)
                self.assertIsNone(reason)
                rec = ActionRecord.model_validate_json(rec.model_dump_json())
                self.assertEqual(rec.earliest_contact_time_ms(), 600.08)
                self.assertEqual(rec.labels.shot_type, expected)
                self.assertEqual(_encode_targets(rec)[3], -1 if expected == "unknown" else SHOT_TYPES.index("other"))
                self.assertEqual(_encode_targets(rec)[0], 2)
