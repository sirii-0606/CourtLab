import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from cricketlab.__main__ import build_parser, run
from cricketlab.evaluation import compare_models_paired, summarize_horizon_predictions
from cricketlab.ingest import generate_synthetic_cricket_dataset
from cricketlab.movement_analysis import analyze_movement_records
from cricketlab.research import pilot_readiness
from cricketlab.storage import read_actions, read_review_audits
from scripts import ingest_stage1_subagent_reviews as importer


class ResearchGates(unittest.TestCase):
    def test_validation_only_never_opens_test(self):
        args = build_parser().parse_args([
            "ablate", "--train", "train", "--val", "val", "--test", "sealed",
            "--output", "out", "--validation-only", "--protocol", "configs/research_protocol_v1.yaml",
        ])
        with patch("cricketlab.__main__.read_actions", return_value=[]) as read, patch(
            "cricketlab.__main__.run_ablations"
        ) as ablate:
            run(args)
        self.assertEqual([str(c.args[0]) for c in read.call_args_list], ["train", "val"])
        self.assertIsNone(ablate.call_args.kwargs["test_loader"])
        self.assertFalse(ablate.call_args.kwargs["enable_dino"])

    def test_audit_reimport_and_agreement_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = generate_synthetic_cricket_dataset(root/"ds", num_players=4, actions_per_player=2)
            manifest = Path(summary["manifests"]["train"])
            before = manifest.read_bytes()
            actions = read_actions(manifest)
            audit = root/"review_audit.jsonl"
            a, b = root/"a.json", root/"b.json"
            rows = [dict(action_id=r.action_id, technique_overall=1, contact_class="clean",
                         shot_type="cut", contact_interval_ms=[800, 840], rationale="Controlled")
                    for r in actions]
            for f in (a,b):
                f.write_text(json.dumps(dict(reviewer_id=f.stem, reviews=rows)))
            with patch.object(importer, "MANIFEST", manifest):
                importer.import_round(a,b,audit)
                original = audit.read_bytes()
                self.assertEqual(importer.import_round(a,b,audit), (0,0))
                self.assertEqual(original, audit.read_bytes())
                rows[0]["technique_overall"] = 2
                b.write_text(json.dumps(dict(reviewer_id="b", reviews=rows)))
                self.assertEqual(importer.import_round(a,b,audit), (0,1))
                self.assertEqual(len(read_review_audits(audit)), 2*len(actions)+1)
                self.assertEqual(manifest.read_bytes(), before)
            protocol = yaml.safe_load(Path("configs/research_protocol_v1.yaml").read_text(encoding="utf8"))
            report = pilot_readiness(actions, audit, protocol)
            self.assertEqual(report["grade_counts"]["unknown"], 1)
            self.assertEqual(report["sample_size_estimate"]["usable_pilot_actions"], len(actions)-1)

    def test_shot_families_cannot_pool_past_count_gate(self):
        records = [dict(action_id=f"{p}_{i}", player_id=str(p), session_id=str(i%2),
                        shot_type="cut" if p<3 else "pull", view="side", grade=i%3,
                        features={"head_displacement": float(i)})
                   for p in range(6) for i in range(6)]
        report = analyze_movement_records(records, bootstrap_samples=5)
        self.assertFalse(report["summary"]["meets_shared_batter_gate"])
        self.assertEqual(report["shared_trends_by_shot"], {})
        for row in records:
            row["shot_type"] = "cut"
        report = analyze_movement_records(records, bootstrap_samples=5)
        self.assertEqual(report["shared_trends_by_shot"]["cut"]["head_displacement"]["players"], 6)

    def test_all_withheld_has_no_accepted_metrics(self):
        rows = [dict(action_id="a", player_id="p", status="out_of_distribution",
                     truth=dict(technique=2, shot_type="cut", contact="clean"),
                     prediction=dict(technique=dict(poor=0., acceptable=0., good=1.)))]
        report = summarize_horizon_predictions(rows)
        self.assertEqual(report["technique"]["count"], 0)
        self.assertEqual(report["coverage"], 0.)

    def test_missing_prediction_rows_cannot_inflate_coverage(self):
        with self.assertRaises(ValueError):
            compare_models_paired([{"action_id": "missing"}], [])
