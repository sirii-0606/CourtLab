"""Unit and CLI tests for PitchLab video collection, manifest splitting, and footage auditing."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cricketlab.__main__ import build_parser, run as run_cli
from cricketlab.audit import audit_footage_manifest
from cricketlab.collection import (
    import_cutlist,
    import_video_folder,
    resolve_manifest_base_dir,
    slice_video_clip,
    split_reviewed_manifest,
)
from cricketlab.ingest import ingest_action, probe_video, write_synthetic_action_videos
from cricketlab.schemas import ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions, read_json, write_actions, write_jsonl


class TestSliceVideoClip(unittest.TestCase):
    def test_slice_preserves_fps_and_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            front, _side, _contact_ms = write_synthetic_action_videos(
                tmp_dir / "src",
                action_id="LONG_01",
                technique_level=2,
                contact_class="clean",
                shot_type="cover_drive",
                fps=30.0,
                duration_sec=2.0,
                width=320,
                height=240,
                seed=7,
                include_side=False,
            )
            out_clip = tmp_dir / "clips" / "sub.mp4"
            info = slice_video_clip(front, out_clip, start_sec=0.3, end_sec=1.3)
            self.assertTrue(out_clip.is_file())
            probed = probe_video(out_clip)
            self.assertAlmostEqual(probed["fps"], 30.0, delta=0.5)
            self.assertEqual(probed["width"], 320)
            self.assertEqual(probed["height"], 240)
            self.assertEqual(probed["frame_count"], 30)
            self.assertEqual(info["frame_count"], 30)

    def test_slice_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            front, _, _ = write_synthetic_action_videos(
                tmp_dir / "src",
                action_id="VAL_01",
                technique_level=1,
                contact_class="edge",
                shot_type="cut",
                fps=30.0,
                duration_sec=1.2,
                seed=11,
                include_side=False,
            )
            bad_out = tmp_dir / "bad.mp4"
            with self.assertRaises(ValueError):
                slice_video_clip(front, bad_out, start_sec=0.8, end_sec=0.4)
            with self.assertRaises(ValueError):
                slice_video_clip(front, bad_out, start_sec=0.5, end_sec=0.5)
            with self.assertRaises(ValueError):
                slice_video_clip(front, bad_out, start_sec=-0.1, end_sec=0.5)
            # 0.1s at 30 fps = 3 frames (< 6 frame minimum)
            with self.assertRaises(ValueError):
                slice_video_clip(front, bad_out, start_sec=0.2, end_sec=0.3)
            self.assertFalse(bad_out.exists())


class TestImportCutlist(unittest.TestCase):
    def test_import_csv_paired_and_single_view_and_jsonl_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            front_src, side_src, _ = write_synthetic_action_videos(
                tmp_dir / "sources",
                action_id="RAW_PAIR",
                technique_level=2,
                contact_class="clean",
                shot_type="straight_drive",
                fps=30.0,
                duration_sec=2.0,
                seed=21,
                include_side=True,
            )
            online_src, _, _ = write_synthetic_action_videos(
                tmp_dir / "sources",
                action_id="RAW_ONLINE",
                technique_level=0,
                contact_class="miss",
                shot_type="pull",
                fps=30.0,
                duration_sec=2.0,
                seed=22,
                include_side=False,
            )

            cutlist_csv = tmp_dir / "cutlist.csv"
            with cutlist_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "action_id",
                        "player_id",
                        "session_id",
                        "camera_view",
                        "source_video",
                        "start_sec",
                        "end_sec",
                        "contact_sec",
                        "offset_ms",
                        "shot_type",
                        "handedness",
                        "skill_band",
                        "source_url",
                        "license_note",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "action_id": "ACT_PAIR_01",
                        "player_id": "P101",
                        "session_id": "S101",
                        "camera_view": "front",
                        "source_video": str(front_src),
                        "start_sec": "0.2",
                        "end_sec": "1.6",
                        "contact_sec": "1.2",
                        "offset_ms": "8.5",
                        "shot_type": "straight_drive",
                        "handedness": "right",
                        "skill_band": "advanced",
                        "source_url": "https://example.org/nets-1",
                        "license_note": "academy-consented",
                    }
                )
                writer.writerow(
                    {
                        "action_id": "ACT_PAIR_01",
                        "player_id": "P101",
                        "session_id": "S101",
                        "camera_view": "side",
                        "source_video": str(side_src),
                        "start_sec": "0.2",
                        "end_sec": "1.6",
                        "contact_sec": "1.2",
                        "offset_ms": "8.5",
                        "shot_type": "straight_drive",
                        "handedness": "right",
                        "skill_band": "advanced",
                        "source_url": "https://example.org/nets-1",
                        "license_note": "academy-consented",
                    }
                )
                writer.writerow(
                    {
                        "action_id": "ACT_SINGLE_01",
                        "player_id": "P102",
                        "session_id": "S102",
                        "camera_view": "side",
                        "source_video": str(online_src),
                        "start_sec": "0.1",
                        "end_sec": "1.5",
                        "contact_sec": "",
                        "offset_ms": "",
                        "shot_type": "pull",
                        "handedness": "left",
                        "skill_band": "professional",
                        "source_url": "https://example.org/broadcast-pull",
                        "license_note": "research-fair-use",
                    }
                )

            out_dir = tmp_dir / "dataset"
            manifest = out_dir / "manifests" / "collected.jsonl"
            summary = import_cutlist(cutlist_csv, out_dir, manifest)

            self.assertEqual(summary["imported_actions"], 2)
            self.assertEqual(summary["paired_actions"], 1)
            self.assertEqual(summary["single_view_actions"], 1)
            self.assertEqual(summary["total_actions"], 2)

            # Verify output file layout
            self.assertTrue((out_dir / "raw/P101/S101/ACT_PAIR_01/front.mp4").is_file())
            self.assertTrue((out_dir / "raw/P101/S101/ACT_PAIR_01/side.mp4").is_file())
            self.assertTrue((out_dir / "raw/P102/S102/ACT_SINGLE_01/side.mp4").is_file())

            actions = read_actions(manifest)
            self.assertEqual([a.action_id for a in actions], ["ACT_PAIR_01", "ACT_SINGLE_01"])
            paired, single = actions

            self.assertEqual(set(paired.cameras.keys()), {"front", "side"})
            self.assertEqual(paired.cameras["front"].path, "raw/P101/S101/ACT_PAIR_01/front.mp4")
            self.assertEqual(paired.cameras["side"].path, "raw/P101/S101/ACT_PAIR_01/side.mp4")
            self.assertAlmostEqual(paired.contact_time_ms(), 1000.0, delta=0.1)
            self.assertAlmostEqual(paired.synchronization.offset_ms, 8.5, delta=0.01)
            self.assertEqual(paired.review_status, ReviewStatus.PENDING)
            self.assertIn("source_url=https://example.org/nets-1", paired.notes)
            self.assertIn("license_note=academy-consented", paired.notes)

            self.assertEqual(set(single.cameras.keys()), {"side"})
            self.assertIsNone(single.contact_time_ms())
            self.assertEqual(single.player.handedness.value, "left")
            self.assertEqual(single.labels.shot_type, "pull")
            base = resolve_manifest_base_dir(manifest)
            self.assertTrue(single.resolve_camera_path("side", base).is_file())

            # Re-import via JSONL updating ACT_SINGLE_01 with front view + adding ACT_NEW_01
            cutlist_jsonl = tmp_dir / "update.jsonl"
            write_jsonl(
                cutlist_jsonl,
                [
                    {
                        "action_id": "ACT_SINGLE_01",
                        "player_id": "P102",
                        "session_id": "S102",
                        "camera_view": "front",
                        "source_video": str(front_src),
                        "start_sec": 0.1,
                        "end_sec": 1.5,
                        "contact_sec": 1.0,
                    },
                    {
                        "action_id": "ACT_NEW_01",
                        "player_id": "P103",
                        "session_id": "S103",
                        "camera_view": "front",
                        "source_video": str(online_src),
                        "start_sec": 0.3,
                        "end_sec": 1.4,
                        "shot_type": "cover_drive",
                    },
                ],
            )
            update_summary = import_cutlist(cutlist_jsonl, out_dir, manifest)
            self.assertEqual(update_summary["created_actions"], 1)
            self.assertEqual(update_summary["updated_actions"], 1)
            self.assertEqual(update_summary["total_actions"], 3)

            actions_after = read_actions(manifest)
            self.assertEqual([a.action_id for a in actions_after], ["ACT_PAIR_01", "ACT_SINGLE_01", "ACT_NEW_01"])
            updated_single = actions_after[1]
            self.assertEqual(set(updated_single.cameras.keys()), {"front", "side"})
            self.assertAlmostEqual(updated_single.contact_time_ms(), 900.0, delta=0.1)


class TestImportVideoFolder(unittest.TestCase):
    def test_pairs_front_and_side_and_handles_standalone_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clips_dir = tmp_dir / "trimmed_clips"
            write_synthetic_action_videos(
                clips_dir,
                action_id="drive_01",
                technique_level=2,
                contact_class="clean",
                shot_type="cover_drive",
                seed=31,
                include_side=True,
            )
            single_front, _, _ = write_synthetic_action_videos(
                clips_dir,
                action_id="cut_02",
                technique_level=1,
                contact_class="edge",
                shot_type="cut",
                seed=32,
                include_side=False,
            )
            self.assertTrue(single_front.name.endswith("_front.mp4"))

            standalone_src, _, _ = write_synthetic_action_videos(
                tmp_dir / "temp_src",
                action_id="tmp_clip",
                technique_level=0,
                contact_class="miss",
                shot_type="pull",
                seed=33,
                include_side=False,
            )
            standalone_dest = clips_dir / "youtube_pull_03.mp4"
            standalone_dest.write_bytes(standalone_src.read_bytes())

            manifest = tmp_dir / "manifests" / "folder_import.jsonl"
            summary = import_video_folder(
                clips_dir,
                manifest,
                player_id="P200",
                session_id="S200",
                default_view="side",
            )
            self.assertEqual(summary["total_actions"], 3)
            self.assertEqual(summary["paired_actions"], 1)
            self.assertEqual(summary["single_view_actions"], 2)

            actions = {a.action_id: a for a in read_actions(manifest)}
            self.assertEqual(set(actions["drive_01"].cameras.keys()), {"front", "side"})
            self.assertEqual(set(actions["cut_02"].cameras.keys()), {"front"})
            self.assertEqual(set(actions["youtube_pull_03"].cameras.keys()), {"side"})

            base = resolve_manifest_base_dir(manifest)
            for action in actions.values():
                self.assertEqual(action.review_status, ReviewStatus.PENDING)
                for view, asset in action.cameras.items():
                    self.assertFalse(Path(asset.path).is_absolute())
                    self.assertTrue(action.resolve_camera_path(view, base).is_file())


class TestSplitReviewedManifest(unittest.TestCase):
    def test_filters_approved_usable_and_enforces_player_disjoint_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            records = []
            # 6 distinct approved players with contact timestamps (usable)
            for i in range(6):
                pid = f"P{i + 1:03d}"
                sid = f"S{i + 1:03d}"
                aid = f"ACT_{pid}_01"
                f_path, s_path, contact_ms = write_synthetic_action_videos(
                    tmp_dir / "raw" / pid / sid / aid,
                    action_id=aid,
                    technique_level=i % 3,
                    contact_class="clean",
                    shot_type="cover_drive",
                    seed=100 + i * 13,
                    include_side=True,
                )
                rec = ingest_action(
                    action_id=aid,
                    player_id=pid,
                    session_id=sid,
                    front_video=f_path,
                    side_video=s_path,
                    contact_ms=contact_ms,
                    base_dir=tmp_dir,
                )
                status = ReviewStatus.ADJUDICATED if i == 0 else ReviewStatus.APPROVED
                records.append(rec.model_copy(update={"review_status": status}))

            # Add 1 pending action, 1 withdrawn-consent action, and 1 missing-contact action
            for tag, updates in (
                ("PENDING", {"review_status": ReviewStatus.PENDING}),
                ("WITHDRAWN", {"review_status": ReviewStatus.APPROVED}),
                ("NOCONTACT", {"review_status": ReviewStatus.APPROVED}),
            ):
                aid = f"ACT_SKIP_{tag}"
                f_path, _, contact_ms = write_synthetic_action_videos(
                    tmp_dir / "raw" / f"P_{tag}" / f"S_{tag}" / aid,
                    action_id=aid,
                    technique_level=1,
                    contact_class="edge",
                    shot_type="cut",
                    seed=200 + len(records) * 19,
                    include_side=False,
                )
                rec = ingest_action(
                    action_id=aid,
                    player_id=f"P_{tag}",
                    session_id=f"S_{tag}",
                    front_video=f_path,
                    contact_ms=None if tag == "NOCONTACT" else contact_ms,
                    base_dir=tmp_dir,
                )
                if tag == "WITHDRAWN":
                    rec = rec.model_copy(
                        update={"player": rec.player.model_copy(update={"consent_status": "withdrawn"})}
                    )
                rec = rec.model_copy(update=updates)
                records.append(rec)

            source_manifest = tmp_dir / "manifests" / "all_reviewed.jsonl"
            write_actions(source_manifest, records)

            splits_dir = tmp_dir / "splits"
            summary = split_reviewed_manifest(
                source_manifest,
                splits_dir,
                train_ratio=0.65,
                val_ratio=0.17,
                seed=42,
            )

            self.assertEqual(summary["total_input"], 9)
            self.assertEqual(summary["usable_actions"], 6)
            self.assertEqual(summary["excluded"]["unreviewed_or_rejected"], 1)
            self.assertEqual(summary["excluded"]["withdrawn_consent"], 1)
            self.assertEqual(summary["excluded"]["missing_contact"], 1)

            train = read_actions(splits_dir / "train.jsonl")
            val = read_actions(splits_dir / "validation.jsonl")
            test = read_actions(splits_dir / "test.jsonl")
            self.assertEqual(len(train) + len(val) + len(test), 6)

            stats = assert_player_disjoint_splits({"train": train, "validation": val, "test": test})
            self.assertGreaterEqual(stats["train"]["players"], 1)
            self.assertGreaterEqual(stats["validation"]["players"], 1)
            self.assertGreaterEqual(stats["test"]["players"], 1)

            for split_name, subset in (("train", train), ("validation", val), ("test", test)):
                split_base = resolve_manifest_base_dir(splits_dir / f"{split_name}.jsonl")
                for action in subset:
                    self.assertEqual(action.split, split_name)
                    for view in action.cameras:
                        self.assertTrue(action.resolve_camera_path(view, split_base).is_file())


class TestAuditFootageManifest(unittest.TestCase):
    def test_audit_metrics_inspection_frames_and_failure_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Action 1: dual-view with contact timestamp
            f1, s1, c1 = write_synthetic_action_videos(
                tmp_dir / "raw/P01/S01/A01",
                action_id="A01",
                technique_level=2,
                contact_class="clean",
                shot_type="cover_drive",
                seed=51,
                include_side=True,
            )
            a1 = ingest_action(
                action_id="A01",
                player_id="P01",
                session_id="S01",
                front_video=f1,
                side_video=s1,
                contact_ms=c1,
                base_dir=tmp_dir,
            )
            # Action 2: single-view online clip without contact timestamp
            f2, _, _ = write_synthetic_action_videos(
                tmp_dir / "raw/P02/S02/A02",
                action_id="A02",
                technique_level=1,
                contact_class="miscued",
                shot_type="pull",
                seed=52,
                include_side=False,
            )
            a2 = ingest_action(
                action_id="A02",
                player_id="P02",
                session_id="S02",
                side_video=f2,
                contact_ms=None,
                base_dir=tmp_dir,
            )
            # Action 3: valid schema record whose video file gets deleted before audit
            f3, _, c3 = write_synthetic_action_videos(
                tmp_dir / "raw/P03/S03/A03",
                action_id="A03",
                technique_level=0,
                contact_class="miss",
                shot_type="cut",
                seed=53,
                include_side=False,
            )
            a3 = ingest_action(
                action_id="A03",
                player_id="P03",
                session_id="S03",
                front_video=f3,
                contact_ms=c3,
                base_dir=tmp_dir,
            )
            f3.unlink()

            manifest = tmp_dir / "manifests" / "audit_input.jsonl"
            write_actions(manifest, [a1, a2, a3])

            audit_out = tmp_dir / "audit_out"
            report = audit_footage_manifest(manifest, audit_out, backend="mock", enable_dino=False)

            report_file = audit_out / "audit_report.json"
            self.assertTrue(report_file.is_file())
            persisted = read_json(report_file)

            self.assertEqual(persisted["backend"], "mock")
            self.assertFalse(persisted["is_real_backend"])
            self.assertEqual(persisted["audit_scope"], "deterministic_mock_verification")
            self.assertEqual(persisted["total_actions"], 3)
            self.assertEqual(persisted["succeeded_actions"], 2)
            self.assertEqual(persisted["failed_actions"], 1)
            self.assertEqual(persisted["failures"][0]["action_id"], "A03")

            self.assertIsNotNone(persisted["latency_ms"]["p50"])
            self.assertIsNotNone(persisted["latency_ms"]["p95"])
            self.assertGreaterEqual(persisted["latency_ms"]["p95"], persisted["latency_ms"]["p50"])
            self.assertGreater(persisted["pose_coverage"]["overall_mean"], 0.5)
            self.assertGreater(persisted["pose_coverage"]["front_mean"], 0.5)
            self.assertGreater(persisted["pose_coverage"]["side_mean"], 0.5)
            self.assertIsNotNone(persisted["bat_track_coverage"]["overall_mean"])
            self.assertIsNotNone(persisted["ball_track_coverage"]["overall_mean"])

            # Single-view actions trigger sync warnings
            self.assertEqual(persisted["sync_summary"]["dual_camera_actions"], 1)
            self.assertEqual(persisted["sync_summary"]["single_camera_actions"], 2)
            self.assertGreaterEqual(persisted["sync_summary"]["actions_with_sync_warnings"], 2)

            # Inspection frames saved for A01 (both precontact & contact for front+side) and A02 (side precontact)
            by_id = {entry["action_id"]: entry for entry in persisted["actions"]}
            for key in ("front_precontact", "front_contact", "side_precontact", "side_contact"):
                self.assertIn(key, by_id["A01"]["inspection_frames"])
                self.assertTrue((audit_out / by_id["A01"]["inspection_frames"][key]).is_file())
            self.assertIn("side_precontact", by_id["A02"]["inspection_frames"])
            self.assertTrue((audit_out / by_id["A02"]["inspection_frames"]["side_precontact"]).is_file())
            self.assertEqual(report["report_path"], str(report_file.resolve()))


class TestCLISubcommandsAndWslScript(unittest.TestCase):
    def test_five_new_cli_subcommands_end_to_end(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Prepare 3 synthetic players so split-manifest works cleanly
            src_videos = []
            for idx in range(3):
                front, side, contact_ms = write_synthetic_action_videos(
                    tmp_dir / "raw_src",
                    action_id=f"SRC_{idx}",
                    technique_level=idx % 3,
                    contact_class="clean",
                    shot_type="cover_drive",
                    fps=30.0,
                    duration_sec=1.6,
                    seed=70 + idx * 17,
                    include_side=True,
                )
                src_videos.append((front, side, contact_ms))

            # 1. slice-video
            sliced = tmp_dir / "sliced" / "clip.mp4"
            args = parser.parse_args(
                [
                    "slice-video",
                    "--source",
                    str(src_videos[0][0]),
                    "--output",
                    str(sliced),
                    "--start",
                    "0.2",
                    "--end",
                    "1.2",
                ]
            )
            res_slice = run_cli(args)
            self.assertTrue(sliced.is_file())
            self.assertGreaterEqual(res_slice["frame_count"], 25)

            # 2. import-cutlist
            cutlist = tmp_dir / "cutlist.jsonl"
            rows = []
            for idx, (front, side, _c) in enumerate(src_videos):
                pid = f"P{idx + 1:02d}"
                sid = f"S{idx + 1:02d}"
                aid = f"CLI_ACT_{idx + 1:02d}"
                rows.append(
                    {
                        "action_id": aid,
                        "player_id": pid,
                        "session_id": sid,
                        "camera_view": "front",
                        "source_video": str(front),
                        "start_sec": 0.1,
                        "end_sec": 1.4,
                        "contact_sec": 1.0,
                        "shot_type": "cover_drive",
                    }
                )
                rows.append(
                    {
                        "action_id": aid,
                        "player_id": pid,
                        "session_id": sid,
                        "camera_view": "side",
                        "source_video": str(side),
                        "start_sec": 0.1,
                        "end_sec": 1.4,
                        "contact_sec": 1.0,
                        "shot_type": "cover_drive",
                    }
                )
            write_jsonl(cutlist, rows)

            cut_out = tmp_dir / "collected"
            cut_manifest = cut_out / "manifests" / "raw.jsonl"
            res_cut = run_cli(
                parser.parse_args(
                    [
                        "import-cutlist",
                        "--cutlist",
                        str(cutlist),
                        "--output-dir",
                        str(cut_out),
                        "--manifest",
                        str(cut_manifest),
                    ]
                )
            )
            self.assertEqual(res_cut["total_actions"], 3)

            # 3. import-folder
            folder_manifest = tmp_dir / "folder_manifest.jsonl"
            res_folder = run_cli(
                parser.parse_args(
                    [
                        "import-folder",
                        "--folder",
                        str(tmp_dir / "raw_src"),
                        "--manifest",
                        str(folder_manifest),
                        "--player-id",
                        "P99",
                        "--session-id",
                        "S99",
                        "--default-view",
                        "side",
                    ]
                )
            )
            self.assertEqual(res_folder["total_actions"], 3)
            self.assertEqual(res_folder["paired_actions"], 3)

            # Approve imported actions so split-manifest can split them
            approved = [
                a.model_copy(update={"review_status": ReviewStatus.APPROVED})
                for a in read_actions(cut_manifest)
            ]
            write_actions(cut_manifest, approved)

            # 4. split-manifest
            splits_dir = cut_out / "splits"
            res_split = run_cli(
                parser.parse_args(
                    [
                        "split-manifest",
                        "--manifest",
                        str(cut_manifest),
                        "--output-dir",
                        str(splits_dir),
                        "--train-ratio",
                        "0.5",
                        "--val-ratio",
                        "0.25",
                        "--seed",
                        "42",
                    ]
                )
            )
            self.assertEqual(res_split["usable_actions"], 3)
            self.assertTrue((splits_dir / "train.jsonl").is_file())
            self.assertTrue((splits_dir / "validation.jsonl").is_file())
            self.assertTrue((splits_dir / "test.jsonl").is_file())

            # 5. audit-footage (also verify via subprocess python -m cricketlab)
            audit_dir = tmp_dir / "cli_audit"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cricketlab",
                    "audit-footage",
                    "--manifest",
                    str(cut_manifest),
                    "--output",
                    str(audit_dir),
                    "--backend",
                    "mock",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["backend"], "mock")
            self.assertEqual(payload["succeeded_actions"], 3)
            self.assertTrue((audit_dir / "audit_report.json").is_file())

    def test_setup_real_wsl_script_updated_for_cricketlab(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_real_wsl.sh"
        raw = script_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "setup_real_wsl.sh must use LF line endings for WSL bash")
        text = raw.decode("utf-8")
        self.assertIn("import cricketlab", text)
        self.assertIn("PitchLab", text)
        self.assertIn("requirements-real.txt", text)
        self.assertIn("torch.cuda.is_available()", text)
        self.assertNotIn("CricketLab", text)
        self.assertNotIn("CourtLab", text)
        self.assertNotIn("shot_prototype", text)

    def test_auto_annotate_manifest_mock_pipeline(self):
        from cricketlab.auto_annotate import auto_annotate_manifest
        from cricketlab.storage import read_review_audits

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clips_dir = tmp_dir / "clips"
            for idx, (tech, shot) in enumerate(
                [(2, "cover_drive"), (1, "pull"), (0, "cut"), (2, "straight_drive"), (1, "defensive"), (0, "flick")]
            ):
                write_synthetic_action_videos(
                    clips_dir,
                    action_id=f"clip_{idx}",
                    technique_level=tech,
                    contact_class="clean" if tech == 2 else "miscued",
                    shot_type=shot,
                    seed=100 + idx,
                    include_side=False,
                )
            unlabeled = tmp_dir / "manifests" / "unlabeled.jsonl"
            import_video_folder(clips_dir, unlabeled, player_id="P_AUTO", session_id="S_AUTO", default_view="front")

            annotated = tmp_dir / "manifests" / "annotated.jsonl"
            audit_file = tmp_dir / "manifests" / "review_audit.jsonl"
            res = auto_annotate_manifest(unlabeled, annotated, audit_path=audit_file, backend="mock")
            self.assertEqual(res["total_actions"], 6)
            self.assertEqual(res["counts"]["approved"], 6)
            records = read_actions(annotated)
            for rec in records:
                self.assertIsNotNone(rec.contact_time_ms())
                self.assertIn(rec.labels.technique.overall, (0, 1, 2))
                self.assertEqual(rec.review_status, ReviewStatus.APPROVED)
            audits = read_review_audits(audit_file)
            self.assertEqual(len(audits), 6)
            self.assertEqual(audits[0].reviewer_id, "auto_sam3d_v1")


if __name__ == "__main__":
    unittest.main()
