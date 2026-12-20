"""Unit and FastAPI ASGI tests for PitchLab manual annotation studio, CVAT import, and agreement."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest

import httpx

from cricketlab.annotation import (
    compute_dataset_agreement,
    export_cvat_tasks,
    import_cvat_annotations,
    load_annotation_queue,
    save_action_annotation,
)
from cricketlab.api import create_app
from cricketlab.ingest import ingest_action, write_synthetic_action_videos
from cricketlab.schemas import ActionLabels, ContactLabel, ReviewStatus, TechniqueAssessment
from cricketlab.storage import read_actions, read_review_audits, write_actions, write_json


def _make_demo_manifest(dataset_dir: Path) -> Path:
    """Create a 3-action manifest (2 dual-view pending/unreviewed, 1 single-view approved)."""
    actions = []

    # Action 1: Dual-view, pending & unreviewed
    f1, s1, _ = write_synthetic_action_videos(
        dataset_dir / "raw" / "P001" / "S001" / "ACT_ANN_001",
        action_id="ACT_ANN_001",
        technique_level=2,
        contact_class="clean",
        shot_type="cover_drive",
        seed=11,
    )
    a1 = ingest_action(
        action_id="ACT_ANN_001",
        player_id="P001",
        session_id="S001",
        front_video=f1,
        side_video=s1,
        base_dir=dataset_dir,
        shot_type="other",
        contact_ms=None,
    )
    a1 = a1.model_copy(update={"review_status": ReviewStatus.PENDING})
    actions.append(a1)

    # Action 2: Dual-view, pending & unreviewed
    f2, s2, _ = write_synthetic_action_videos(
        dataset_dir / "raw" / "P002" / "S002" / "ACT_ANN_002",
        action_id="ACT_ANN_002",
        technique_level=0,
        contact_class="edge",
        shot_type="pull",
        seed=22,
    )
    a2 = ingest_action(
        action_id="ACT_ANN_002",
        player_id="P002",
        session_id="S002",
        front_video=f2,
        side_video=s2,
        base_dir=dataset_dir,
        shot_type="other",
        contact_ms=None,
    )
    a2 = a2.model_copy(update={"review_status": ReviewStatus.PENDING})
    actions.append(a2)

    # Action 3: Single-view (side only), already approved
    _, s3, c3 = write_synthetic_action_videos(
        dataset_dir / "raw" / "P003" / "S003" / "ACT_ANN_003",
        action_id="ACT_ANN_003",
        technique_level=1,
        contact_class="miscued",
        shot_type="cut",
        seed=33,
    )
    a3 = ingest_action(
        action_id="ACT_ANN_003",
        player_id="P003",
        session_id="S003",
        front_video=None,
        side_video=s3,
        base_dir=dataset_dir,
        shot_type="cut",
        contact_ms=c3,
    )
    a3 = a3.model_copy(
        update={
            "review_status": ReviewStatus.APPROVED,
            "labels": ActionLabels(
                technique=TechniqueAssessment(overall=1),
                contact=ContactLabel(contact_class="miscued"),
                shot_type="cut",
            ),
        }
    )
    actions.append(a3)

    manifest_path = dataset_dir / "manifests" / "annotate.jsonl"
    write_actions(manifest_path, actions)
    return manifest_path


class TestAnnotationStudio(unittest.TestCase):
    def test_import_cvat_annotations_tracks_and_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_demo_manifest(root / "dataset")
            actions = read_actions(manifest)
            exported_path = export_cvat_tasks(actions, root / "cvat_export.json")
            exported = json.loads(exported_path.read_text(encoding="utf-8"))

            # Enrich exported CVAT JSON with batter/bat/ball tracks and nullable event timestamps
            exported["tasks"][0]["tracks"] = [
                {
                    "id": 1,
                    "label": "bat",
                    "view": "side",
                    "shapes": [
                        {"frame": 12, "xtl": 100, "ytl": 80, "xbr": 130, "ybr": 200, "occluded": 0},
                        {"frame": 8, "xtl": 95, "ytl": 75, "xbr": 125, "ybr": 195, "occluded": 0},
                    ],
                },
                {
                    "id": 2,
                    "label": "ball",
                    "view": "front",
                    "shapes": [
                        {"frame": 10, "bbox": [50, 60, 12, 12], "occluded": 1},
                    ],
                },
            ]
            exported["tasks"][0]["annotations"] = [
                {"label": "batter", "frame": 8, "view": "side", "bbox_xyxy": [40, 20, 180, 320]},
            ]
            exported["tasks"][0]["events"] = {
                "stance": 100.0,
                "bat_ball_contact": {"timestamp_ms": 620.0, "visibility": "visible"},
                "followthrough_end": None,
            }
            cvat_annotated = write_json(root / "cvat_annotated.json", exported)

            parsed = import_cvat_annotations(cvat_annotated)
            self.assertIn("ACT_ANN_001", parsed)
            act1 = parsed["ACT_ANN_001"]
            self.assertEqual(act1["box_counts"], {"batter": 1, "bat": 2, "ball": 1})
            # Bat shapes sorted chronologically (frame 8 before frame 12)
            self.assertEqual([b["frame"] for b in act1["tracks"]["bat"]], [8, 12])
            self.assertEqual(act1["tracks"]["ball"][0]["bbox_xyxy"], [50.0, 60.0, 62.0, 72.0])
            self.assertTrue(act1["tracks"]["ball"][0]["occluded"])
            # Events parsed with nullable preserved
            self.assertEqual(act1["events"]["stance"]["timestamp_ms"], 100.0)
            self.assertEqual(act1["events"]["bat_ball_contact"]["timestamp_ms"], 620.0)
            self.assertIsNone(act1["events"]["followthrough_end"]["timestamp_ms"])

    def test_queue_save_and_multi_reviewer_agreement_functions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_demo_manifest(root / "dataset")
            audit_path = root / "review_audit.jsonl"

            queue = load_annotation_queue(manifest)
            self.assertEqual(queue["counts"]["total"], 3)
            self.assertEqual(queue["counts"]["approved"], 1)
            self.assertEqual(queue["counts"]["pending"], 2)
            self.assertEqual(queue["counts"]["unreviewed"], 2)

            # Coach 1 annotates ACT_ANN_001 and ACT_ANN_002
            updated1, audit1 = save_action_annotation(
                manifest,
                audit_path,
                "ACT_ANN_001",
                {
                    "reviewer_id": "coach_a",
                    "review_status": "approved",
                    "events": {
                        "stance": 80.0,
                        "bat_ball_contact": 580.0,
                        "trigger": None,
                    },
                    "delivery": {"line": "off_stump", "length": "full", "pace_category": "fast"},
                    "technique_overall": 2,
                    "technique_attributes": {
                        "head_stability": 2,
                        "footwork_stride": 2,
                        "balance_alignment": 1,
                        "backlift_bat_path": 2,
                        "body_rotation": "unknown",
                    },
                    "rationale": "Compact front-foot drive.",
                    "contact_class": "clean",
                    "shot_type": "cover_drive",
                    "outcome_class": "four",
                },
            )
            self.assertEqual(updated1.contact_time_ms(), 580.0)
            self.assertIsNone(updated1.events["trigger"].timestamp_ms)
            self.assertEqual(updated1.labels.technique.overall, 2)
            self.assertEqual(updated1.labels.technique.attributes["body_rotation"], "unknown")
            self.assertEqual(updated1.delivery.line, "off_stump")
            self.assertEqual(audit1.reviewer_id, "coach_a")

            save_action_annotation(
                manifest,
                audit_path,
                "ACT_ANN_002",
                {
                    "reviewer_id": "coach_a",
                    "review_status": "approved",
                    "events": {"bat_ball_contact": 640.0},
                    "technique_overall": 0,
                    "contact_class": "edge",
                    "shot_type": "pull",
                },
            )

            # Coach 2 double-annotates ACT_ANN_001 and ACT_ANN_002
            save_action_annotation(
                manifest,
                audit_path,
                "ACT_ANN_001",
                {
                    "reviewer_id": "coach_b",
                    "review_status": "approved",
                    "technique_overall": 2,
                    "contact_class": "clean",
                    "shot_type": "cover_drive",
                },
            )
            save_action_annotation(
                manifest,
                audit_path,
                "ACT_ANN_002",
                {
                    "reviewer_id": "coach_b",
                    "review_status": "approved",
                    "technique_overall": 0,
                    "contact_class": "edge",
                    "shot_type": "pull",
                },
            )

            # Verify persisted manifest & audit trail
            reloaded = {a.action_id: a for a in read_actions(manifest)}
            self.assertEqual(reloaded["ACT_ANN_001"].labels.technique.overall, 2)
            self.assertEqual(reloaded["ACT_ANN_001"].contact_time_ms(), 580.0)
            self.assertEqual(len(read_review_audits(audit_path)), 4)

            agreement = compute_dataset_agreement(audit_path)
            self.assertEqual(agreement["overlap_actions"], 2)
            self.assertEqual(agreement["reviewers"], ["coach_a", "coach_b"])
            self.assertEqual(agreement["technique"]["kappa"], 1.0)
            self.assertEqual(agreement["contact"]["kappa"], 1.0)
            self.assertEqual(agreement["shot_type"]["kappa"], 1.0)
            self.assertEqual(len(agreement["reviewer_pairs"]), 1)

    def test_fastapi_annotation_endpoints_playback_and_security(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_demo_manifest(root / "dataset")
            app = create_app(
                artifacts_dir=root / "artifacts",
                jobs_dir=root / "jobs",
                annotation_manifest=manifest,
            )

            async def _exercise() -> None:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    # 1. Existing health endpoint remains intact
                    health = await client.get("/api/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertTrue(health.json()["ok"])

                    # 2. Queue endpoint
                    q_res = await client.get("/api/annotation/queue")
                    self.assertEqual(q_res.status_code, 200)
                    q_data = q_res.json()
                    self.assertEqual(q_data["counts"]["total"], 3)
                    self.assertEqual(q_data["counts"]["approved"], 1)
                    self.assertEqual(q_data["counts"]["pending"], 2)
                    self.assertEqual(q_data["counts"]["unreviewed"], 2)
                    by_id = {row["action_id"]: row for row in q_data["items"]}
                    self.assertTrue(by_id["ACT_ANN_001"]["has_front"])
                    self.assertTrue(by_id["ACT_ANN_001"]["has_side"])
                    self.assertFalse(by_id["ACT_ANN_003"]["has_front"])
                    self.assertTrue(by_id["ACT_ANN_003"]["has_side"])

                    # Status filter on queue
                    q_pending = await client.get("/api/annotation/queue?status=pending")
                    self.assertEqual(q_pending.status_code, 200)
                    self.assertEqual(len(q_pending.json()["items"]), 2)

                    # 3. Single action GET + playback URLs
                    a_res = await client.get("/api/annotation/action/ACT_ANN_001")
                    self.assertEqual(a_res.status_code, 200)
                    a_data = a_res.json()
                    self.assertEqual(a_data["action"]["action_id"], "ACT_ANN_001")
                    self.assertEqual(a_data["playback"]["front"], "/api/annotation/playback/ACT_ANN_001/front")
                    self.assertEqual(a_data["playback"]["side"], "/api/annotation/playback/ACT_ANN_001/side")
                    self.assertEqual(a_data["audits"], [])

                    # Single-view action has front=None
                    a3_res = await client.get("/api/annotation/action/ACT_ANN_003")
                    self.assertEqual(a3_res.status_code, 200)
                    self.assertIsNone(a3_res.json()["playback"]["front"])
                    self.assertIsNotNone(a3_res.json()["playback"]["side"])

                    # 4. Playback endpoint with Range 206 support
                    pb_full = await client.get("/api/annotation/playback/ACT_ANN_001/side")
                    self.assertEqual(pb_full.status_code, 200)
                    self.assertEqual(pb_full.headers.get("accept-ranges"), "bytes")
                    self.assertGreater(len(pb_full.content), 100)

                    pb_range = await client.get(
                        "/api/annotation/playback/ACT_ANN_001/side",
                        headers={"Range": "bytes=0-127"},
                    )
                    self.assertEqual(pb_range.status_code, 206)
                    self.assertEqual(len(pb_range.content), 128)
                    self.assertTrue(pb_range.headers["content-range"].startswith("bytes 0-127/"))

                    # Missing view on single-view clip returns 404
                    pb_missing = await client.get("/api/annotation/playback/ACT_ANN_003/front")
                    self.assertEqual(pb_missing.status_code, 404)

                    # 5. POST annotation updates (Coach 1 & Coach 2)
                    p1 = await client.post(
                        "/api/annotation/action/ACT_ANN_001",
                        json={
                            "reviewer_id": "coach_01",
                            "review_status": "approved",
                            "events": {
                                "stance": 110,
                                "front_foot_plant": 480,
                                "bat_ball_contact": 600,
                                "followthrough_end": None,
                            },
                            "delivery": {
                                "line": "outside_off",
                                "length": "full",
                                "pace_category": "medium",
                            },
                            "technique_overall": 2,
                            "technique_attributes": {
                                "head_stability": 2,
                                "footwork_stride": 2,
                                "balance_alignment": 2,
                                "backlift_bat_path": 1,
                                "body_rotation": "unknown",
                            },
                            "rationale": "Head still through impact.",
                            "contact_class": "clean",
                            "shot_type": "cover_drive",
                            "outcome_class": "four",
                        },
                    )
                    self.assertEqual(p1.status_code, 200, p1.text)
                    p1_data = p1.json()
                    self.assertEqual(p1_data["action"]["review_status"], "approved")
                    self.assertEqual(p1_data["action"]["events"]["bat_ball_contact"]["timestamp_ms"], 600.0)
                    self.assertIsNone(p1_data["action"]["events"]["followthrough_end"]["timestamp_ms"])
                    self.assertEqual(p1_data["action"]["labels"]["technique"]["overall"], 2)
                    self.assertEqual(p1_data["action"]["labels"]["technique"]["attributes"]["body_rotation"], "unknown")
                    self.assertEqual(p1_data["audit"]["reviewer_id"], "coach_01")

                    # Coach 2 annotates ACT_ANN_001 & ACT_ANN_002; Coach 1 also annotates ACT_ANN_002
                    await client.post(
                        "/api/annotation/action/ACT_ANN_001",
                        json={
                            "reviewer_id": "coach_02",
                            "review_status": "approved",
                            "technique_overall": 1,
                            "contact_class": "clean",
                            "shot_type": "cover_drive",
                        },
                    )
                    await client.post(
                        "/api/annotation/action/ACT_ANN_002",
                        json={
                            "reviewer_id": "coach_01",
                            "review_status": "approved",
                            "events": {"bat_ball_contact": 550},
                            "technique_overall": 0,
                            "contact_class": "edge",
                            "shot_type": "pull",
                        },
                    )
                    await client.post(
                        "/api/annotation/action/ACT_ANN_002",
                        json={
                            "reviewer_id": "coach_02",
                            "review_status": "approved",
                            "events": {"bat_ball_contact": 560},
                            "technique_overall": 0,
                            "contact_class": "edge",
                            "shot_type": "pull",
                        },
                    )

                    # Queue progress reflects updates
                    q_after = (await client.get("/api/annotation/queue")).json()
                    self.assertEqual(q_after["counts"]["approved"], 3)
                    self.assertEqual(q_after["counts"]["pending"], 0)
                    self.assertEqual(q_after["counts"]["unreviewed"], 0)

                    # 6. Agreement endpoint computes weighted technique kappa & unweighted contact/shot kappa
                    ag_res = await client.get("/api/annotation/agreement")
                    self.assertEqual(ag_res.status_code, 200)
                    ag = ag_res.json()
                    self.assertEqual(ag["overlap_actions"], 2)
                    self.assertEqual(ag["technique"]["pairs"], 2)
                    self.assertIsNotNone(ag["technique"]["kappa"])
                    self.assertEqual(ag["contact"]["kappa"], 1.0)
                    self.assertEqual(ag["shot_type"]["kappa"], 1.0)

                    # 7. Path traversal & invalid manifest rejection
                    bad_trav = await client.get("/api/annotation/queue?manifest=../../etc/passwd")
                    self.assertEqual(bad_trav.status_code, 400)
                    bad_ext = await client.get("/api/annotation/queue?manifest=README.md")
                    self.assertEqual(bad_ext.status_code, 400)
                    bad_id = await client.get("/api/annotation/action/..%2Fsecret")
                    self.assertIn(bad_id.status_code, (400, 404))
                    missing_id = await client.get("/api/annotation/action/NON_EXISTENT_ACT")
                    self.assertEqual(missing_id.status_code, 404)

            asyncio.run(_exercise())

    def test_env_var_annotation_manifest_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_legacy = _make_demo_manifest(root / "dataset_legacy")
            manifest_pitchlab_src = _make_demo_manifest(root / "dataset_pitchlab")
            manifest_pitchlab = manifest_pitchlab_src.with_name("pitchlab_queue.jsonl")
            manifest_pitchlab.write_bytes(manifest_pitchlab_src.read_bytes())
            old_legacy = os.environ.get("CRICKETLAB_ANNOTATION_MANIFEST")
            old_pitchlab = os.environ.get("PITCHLAB_ANNOTATION_MANIFEST")
            try:
                # 1. Legacy CRICKETLAB_ANNOTATION_MANIFEST fallback still works
                os.environ.pop("PITCHLAB_ANNOTATION_MANIFEST", None)
                os.environ["CRICKETLAB_ANNOTATION_MANIFEST"] = str(manifest_legacy)
                app_legacy = create_app(artifacts_dir=root / "artifacts", jobs_dir=root / "jobs")

                async def _check(app_inst, expected_name: str) -> None:
                    transport = httpx.ASGITransport(app=app_inst)
                    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                        res = await client.get("/api/annotation/queue")
                        self.assertEqual(res.status_code, 200)
                        self.assertEqual(res.json()["counts"]["total"], 3)
                        self.assertEqual(res.json()["manifest_path"], expected_name)

                asyncio.run(_check(app_legacy, manifest_legacy.name))

                # 2. PITCHLAB_ANNOTATION_MANIFEST takes precedence over CRICKETLAB_ANNOTATION_MANIFEST
                os.environ["PITCHLAB_ANNOTATION_MANIFEST"] = str(manifest_pitchlab)
                app_pitchlab = create_app(artifacts_dir=root / "artifacts", jobs_dir=root / "jobs")
                asyncio.run(_check(app_pitchlab, manifest_pitchlab.name))
            finally:
                if old_legacy is None:
                    os.environ.pop("CRICKETLAB_ANNOTATION_MANIFEST", None)
                else:
                    os.environ["CRICKETLAB_ANNOTATION_MANIFEST"] = old_legacy
                if old_pitchlab is None:
                    os.environ.pop("PITCHLAB_ANNOTATION_MANIFEST", None)
                else:
                    os.environ["PITCHLAB_ANNOTATION_MANIFEST"] = old_pitchlab


    def test_playback_allows_sibling_relative_paths_and_blocks_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = root / "dataset"
            manifests_dir = dataset_dir / "manifests"
            sibling_dir = dataset_dir / "trimmed_p003"
            outside_dir = root / "outside_root"

            _, sibling_side, _ = write_synthetic_action_videos(
                sibling_dir,
                action_id="ACT_SIBLING",
                technique_level=2,
                contact_class="clean",
                shot_type="cover_drive",
                seed=44,
            )
            _, outside_side, _ = write_synthetic_action_videos(
                outside_dir,
                action_id="ACT_OUTSIDE",
                technique_level=1,
                contact_class="edge",
                shot_type="cut",
                seed=55,
            )
            secret_env = dataset_dir / "secret.env"
            secret_env.write_text("SECRET=1\n", encoding="utf-8")

            # Action with valid sibling ../ path (as written by import-folder / split-manifest)
            act_sibling = ingest_action(
                action_id="ACT_SIBLING",
                player_id="P004",
                session_id="S004",
                side_video=sibling_side,
            )
            sib_cam = act_sibling.cameras["side"].model_copy(
                update={"path": f"../trimmed_p003/{sibling_side.name}"}
            )
            act_sibling = act_sibling.model_copy(update={"cameras": {"side": sib_cam}})

            # Action attempting ../../ escape outside allowed roots
            act_escape = ingest_action(
                action_id="ACT_ESCAPE",
                player_id="P005",
                session_id="S005",
                side_video=outside_side,
            )
            esc_cam = act_escape.cameras["side"].model_copy(
                update={"path": f"../../outside_root/{outside_side.name}"}
            )
            act_escape = act_escape.model_copy(update={"cameras": {"side": esc_cam}})

            # Action pointing to a non-video file inside allowed roots
            act_nonvideo = ingest_action(
                action_id="ACT_NONVIDEO",
                player_id="P006",
                session_id="S006",
                side_video=sibling_side,
            )
            nv_cam = act_nonvideo.cameras["side"].model_copy(update={"path": "../secret.env"})
            act_nonvideo = act_nonvideo.model_copy(update={"cameras": {"side": nv_cam}})

            manifest = manifests_dir / "unlabeled.jsonl"
            write_actions(manifest, [act_sibling, act_escape, act_nonvideo])

            app = create_app(
                artifacts_dir=root / "artifacts",
                jobs_dir=root / "jobs",
                annotation_manifest=manifest,
            )

            async def _check() -> None:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    ok_res = await client.get("/api/annotation/playback/ACT_SIBLING/side")
                    self.assertEqual(ok_res.status_code, 200)
                    self.assertGreater(len(ok_res.content), 100)

                    esc_res = await client.get("/api/annotation/playback/ACT_ESCAPE/side")
                    self.assertEqual(esc_res.status_code, 404)

                    nv_res = await client.get("/api/annotation/playback/ACT_NONVIDEO/side")
                    self.assertEqual(nv_res.status_code, 404)

            asyncio.run(_check())


if __name__ == "__main__":
    unittest.main()
