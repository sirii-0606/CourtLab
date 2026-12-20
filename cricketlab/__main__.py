"""Unified command-line interface for PitchLab."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from .annotation import (
    compute_pilot_report,
    estimate_sample_size_from_pilot,
    export_cvat_tasks,
    record_coach_review,
)
from .audit import audit_footage_manifest
from .collection import (
    import_cutlist,
    import_video_folder,
    slice_video_clip,
    split_reviewed_manifest,
)
from .evaluation import evaluate_bundle, run_ablations
from .features import CricketFeatureExtractor, FeatureCache
from .inference import CricketPredictor
from .ingest import generate_synthetic_cricket_dataset, ingest_action
from .movement_analysis import run_movement_analysis
from .schemas import HORIZONS_MS, ReviewStatus
from .splits import check_dataset_readiness, detect_reencoded_duplicates
from .storage import atomic_write, export_json_schemas, read_actions, write_actions, write_json
from .sync import check_sync_quality
from .training import fit_cricket_bundle, save_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cricketlab",
        description="PitchLab: Pre-contact dual-camera cricket batting prediction & video analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo-setup
    demo = sub.add_parser("demo-setup", help="Generate synthetic cricket pilot data, train TCN, evaluate & ablate")
    demo.add_argument("--output", type=Path, default=Path("artifacts/cricket-pilot"))
    demo.add_argument("--players", type=int, default=10)
    demo.add_argument("--actions-per-player", type=int, default=3)
    demo.add_argument("--epochs", type=int, default=24)
    demo.add_argument("--enable-dino", action="store_true")
    demo.add_argument("--seed", type=int, default=42)

    # export-schemas
    sch = sub.add_parser("export-schemas", help="Export JSON Schemas for core Pydantic contracts")
    sch.add_argument("--output", type=Path, default=Path("data/schemas"))

    # ingest
    ing = sub.add_parser("ingest", help="Validate and append one batting action to a manifest")
    ing.add_argument("--manifest", type=Path, required=True)
    ing.add_argument("--action-id", required=True)
    ing.add_argument("--player-id", required=True)
    ing.add_argument("--session-id", required=True)
    ing.add_argument("--front", type=Path)
    ing.add_argument("--side", type=Path)
    ing.add_argument("--handedness", default="right", choices=("right", "left", "unknown"))
    ing.add_argument("--offset-ms", type=float, default=0.0)
    ing.add_argument("--uncertainty-ms", type=float, default=4.0)
    ing.add_argument("--shot-type", default="other")
    ing.add_argument("--contact-ms", type=float)

    # slice-video
    slc = sub.add_parser("slice-video", help="Cut a sub-clip from a source video preserving FPS and dimensions")
    slc.add_argument("--source", type=Path, required=True)
    slc.add_argument("--output", type=Path, required=True)
    slc.add_argument("--start", type=float, required=True)
    slc.add_argument("--end", type=float, required=True)

    # import-cutlist
    cut = sub.add_parser("import-cutlist", help="Slice clips from a CSV/JSONL cutlist and register into a manifest")
    cut.add_argument("--cutlist", type=Path, required=True)
    cut.add_argument("--output-dir", type=Path, required=True)
    cut.add_argument("--manifest", type=Path, required=True)

    # import-folder
    fld = sub.add_parser("import-folder", help="Scan a folder of trimmed MP4 clips and generate an ActionRecord manifest")
    fld.add_argument("--folder", type=Path, required=True)
    fld.add_argument("--manifest", type=Path, required=True)
    fld.add_argument("--player-id", required=True)
    fld.add_argument("--session-id", required=True)
    fld.add_argument("--default-view", default="side", choices=("front", "side"))
    fld.add_argument("--handedness", default="right", choices=("right", "left", "unknown"))
    fld.add_argument("--skill-band", default="intermediate", choices=("beginner", "intermediate", "advanced", "professional", "unknown"))
    fld.add_argument("--shot-type", default="other")

    # split-manifest
    spl = sub.add_parser("split-manifest", help="Filter approved/usable actions into player-disjoint train/val/test manifests")
    spl.add_argument("--manifest", type=Path, required=True)
    spl.add_argument("--output-dir", type=Path, required=True)
    spl.add_argument("--train-ratio", type=float, default=0.7)
    spl.add_argument("--val-ratio", type=float, default=0.15)
    spl.add_argument("--seed", type=int, default=42)

    # audit-footage
    aud = sub.add_parser("audit-footage", help="Audit a footage manifest for latency, pose/bat/ball coverage, and sync")
    aud.add_argument("--manifest", type=Path, required=True)
    aud.add_argument("--output", type=Path, required=True)
    aud.add_argument("--backend", default="mock", choices=("mock", "real"))
    aud.add_argument("--enable-dino", action="store_true")
    aud.add_argument("--yolo-weights", type=str)
    aud.add_argument("--base-dir", type=Path)

    # sync-check
    syn = sub.add_parser("sync-check", help="Check dual-camera synchronization metadata across a manifest")
    syn.add_argument("--manifest", type=Path, required=True)
    syn.add_argument("--output", type=Path)

    # check-data
    chk = sub.add_parser("check-data", help="Verify player-disjoint splits, consent, contact events, and balance")
    chk.add_argument("--train", type=Path, required=True)
    chk.add_argument("--val", type=Path)
    chk.add_argument("--test", type=Path)
    chk.add_argument("--base-dir", type=Path)
    chk.add_argument("--ood-k", type=int, default=3)
    chk.add_argument("--check-reencodes", action="store_true", help="Scan videos for re-encoded duplicate deliveries across splits")

    # extract
    ext = sub.add_parser("extract", help="Extract strictly causal pre-contact multimodal features")
    ext.add_argument("--manifest", type=Path, required=True)
    ext.add_argument("--action-id", required=True)
    ext.add_argument("--backend", default="mock", choices=("mock", "real"))
    ext.add_argument("--horizon-ms", type=int, default=200)
    ext.add_argument("--enable-dino", action="store_true")
    ext.add_argument("--yolo-weights", type=str)
    ext.add_argument("--output", type=Path, required=True)

    # export-cvat
    cvat = sub.add_parser("export-cvat", help="Export CVAT annotation task manifest")
    cvat.add_argument("--manifest", type=Path, required=True)
    cvat.add_argument("--output", type=Path, required=True)

    # train
    tr = sub.add_parser("train", help="Train a causal multimodal PitchLab bundle")
    tr.add_argument("--train", type=Path, required=True)
    tr.add_argument("--val", type=Path)
    tr.add_argument("--test", type=Path)
    tr.add_argument("--base-dir", type=Path)
    tr.add_argument("--bundle", type=Path, required=True)
    tr.add_argument("--backend", default="mock", choices=("mock", "real"))
    tr.add_argument("--enable-dino", action="store_true")
    tr.add_argument("--temporal-encoder", default="tcn", choices=("pooled_mlp", "tcn", "gru", "transformer"))
    tr.add_argument("--fusion-mode", default="gated", choices=("gated", "concat"))
    tr.add_argument("--enable-outcome-head", action="store_true")
    tr.add_argument("--hierarchical", action="store_true", help="Predict good first, then acceptable versus poor conditional on non-good")
    tr.add_argument("--enable-full-video-aux", action="store_true", help="Add training-only full-swing dynamics auxiliary target (zero test-time leakage)")
    tr.add_argument("--epochs", type=int, default=28)
    tr.add_argument("--hidden-dim", type=int, default=96)
    tr.add_argument("--ood-k", type=int, default=3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    tr.add_argument("--feature-cache", type=Path)
    tr.add_argument("--yolo-weights", type=str)
    tr.add_argument("--overwrite", action="store_true")

    # evaluate
    ev = sub.add_parser("evaluate", help="Run multi-horizon evaluation on held-out players")
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--base-dir", type=Path)
    ev.add_argument("--bundle", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--collect-telemetry", action="store_true")
    ev.add_argument("--enforce-fps-floor", action="store_true", help="Enforce >=50 fps for 100 ms horizon and >=25 fps for >=200 ms horizons")
    ev.add_argument("--feature-cache", type=Path)
    ev.add_argument("--seed", type=int, default=42)

    # ablate
    ab = sub.add_parser("ablate", help="Run Baselines 0-5 + Full Model ablation suite")
    ab.add_argument("--train", type=Path, required=True)
    ab.add_argument("--val", type=Path, required=True)
    ab.add_argument("--test", type=Path, help="Required unless --validation-only")
    ab.add_argument("--enable-dino", action="store_true", help="Include frozen standalone DINOv3 experiments")
    ab.add_argument("--protocol", type=Path, help="Research YAML with horizons, frame rates and decision thresholds")
    ab.add_argument("--base-dir", type=Path)
    ab.add_argument("--backend", default="mock", choices=("mock", "real"))
    ab.add_argument("--epochs", type=int, default=20)
    ab.add_argument("--seed", type=int, default=42)
    ab.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ab.add_argument("--yolo-weights", type=str)
    ab.add_argument("--feature-cache", type=Path)
    ab.add_argument("--validation-only", action="store_true", help="Select baselines on validation while keeping test sealed")
    ab.add_argument("--output", type=Path, required=True)

    # pilot-report
    pil = sub.add_parser("pilot-report", help="Compute Stage 1 pilot reliability, disagreement table, and Stage 2 sample size")
    pil.add_argument("--audit-file", type=Path, required=True)
    pil.add_argument("--manifest", type=Path, help="Optional pilot manifest for Stage 2 ICC and sample-size estimation")
    pil.add_argument("--output", type=Path)
    pil.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1] / "configs/research_protocol_v1.yaml")
    pil.add_argument("--min-tech-kappa", type=float)
    pil.add_argument("--min-contact-kappa", type=float)
    pil.add_argument("--min-shot-kappa", type=float)
    pil.add_argument("--max-contact-delta-ms", type=float)

    # movement-analysis
    mov = sub.add_parser("movement-analysis", help="Run RQ2 within-batter vs across-batter pre-impact movement analysis")
    mov.add_argument("--manifest", type=Path, required=True)
    mov.add_argument("--output", type=Path, required=True)
    mov.add_argument("--base-dir", type=Path)
    mov.add_argument("--backend", default="mock", choices=("mock", "real"))
    mov.add_argument("--horizon-ms", type=int)
    mov.add_argument("--protocol", type=Path)
    mov.add_argument("--feature-cache", type=Path)
    mov.add_argument("--yolo-weights", type=str)
    mov.add_argument("--bundle", type=Path, help="Optional frozen bundle for pre-cutoff 128D TCN latent DTW")
    mov.add_argument("--min-actions-per-cell", type=int)
    mov.add_argument("--min-batters-per-shot", type=int)
    mov.add_argument("--seed", type=int, default=42)

    # infer
    inf = sub.add_parser("infer", help="Analyze a paired front+side (or single) cricket video clip")
    inf.add_argument("--bundle", type=Path, required=True)
    inf.add_argument("--front", type=Path)
    inf.add_argument("--side", type=Path)
    inf.add_argument("--action-id", default="QUERY_ACTION")
    inf.add_argument("--player-id", default="P_QUERY")
    inf.add_argument("--handedness", default="right", choices=("right", "left", "unknown"))
    inf.add_argument("--offset-ms", type=float, default=0.0)
    inf.add_argument("--contact-ms", type=float)
    inf.add_argument("--output", type=Path, required=True)

    # auto-annotate
    aa = sub.add_parser("auto-annotate", help="AI-assisted offline annotation of contact & technique using SAM 3D Body")
    aa.add_argument("--manifest", type=Path, required=True)
    aa.add_argument("--output-manifest", type=Path, required=True)
    aa.add_argument("--audit-file", type=Path)
    aa.add_argument("--backend", default="real", choices=("mock", "real"))
    aa.add_argument("--enable-dino", action="store_true")
    aa.add_argument("--yolo-weights", type=str)
    aa.add_argument("--base-dir", type=Path)
    aa.add_argument("--reviewer-id", default="auto_sam3d_v1")

    # review
    rev = sub.add_parser("review", help="Save a versioned coach correction or adjudication")
    rev.add_argument("--audit-file", type=Path, required=True)
    rev.add_argument("--action-id", required=True)
    rev.add_argument("--reviewer-id", required=True)
    rev.add_argument("--technique", type=int, choices=(0, 1, 2))
    rev.add_argument("--contact", choices=("miss", "edge", "miscued", "clean", "unknown"))
    rev.add_argument("--shot-type")
    rev.add_argument("--rationale", default="")

    # serve
    srv = sub.add_parser("serve", help="Start the PitchLab FastAPI video analysis dashboard")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--open", action="store_true")
    srv.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/cricket-pilot"))
    srv.add_argument("--bundle", type=Path)

    return parser


def _resolve_base_dir(manifest_path: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    # If manifest lives under <root>/manifests/*.jsonl, resolve relative paths against <root>
    if manifest_path.parent.name == "manifests":
        return manifest_path.parent.parent.resolve()
    return manifest_path.parent.resolve()


def run(args: argparse.Namespace) -> dict:
    if args.command == "export-schemas":
        paths = export_json_schemas(args.output)
        return {"schemas": [str(p) for p in paths]}

    if args.command == "demo-setup":
        out = args.output.resolve()
        dataset_dir = out / "dataset"
        summary = generate_synthetic_cricket_dataset(
            dataset_dir,
            num_players=args.players,
            actions_per_player=args.actions_per_player,
            seed=args.seed,
        )
        train = read_actions(dataset_dir / "manifests/train.jsonl")
        val = read_actions(dataset_dir / "manifests/validation.jsonl")
        test = read_actions(dataset_dir / "manifests/test.jsonl")

        cache_dir = out / "feature_cache"
        bundle = fit_cricket_bundle(
            train,
            val,
            test,
            base_dir=dataset_dir,
            backend="mock",
            enable_dino=args.enable_dino,
            temporal_encoder="tcn",
            fusion_mode="gated",
            epochs=args.epochs,
            seed=args.seed,
            feature_cache_dir=cache_dir,
        )
        bundle_path = save_bundle(out / "cricketlab-pilot.joblib", bundle, overwrite=True)
        predictor = CricketPredictor(bundle_path)
        ev = evaluate_bundle(
            predictor,
            test,
            out,
            base_dir=dataset_dir,
            collect_telemetry=True,
            bootstrap_samples=100,
            seed=args.seed,
        )
        abl = run_ablations(
            train,
            val,
            test,
            out / "ablations",
            base_dir=dataset_dir,
            backend="mock",
            epochs=max(12, args.epochs // 2),
            seed=args.seed,
            feature_cache_dir=cache_dir,
        )
        # Copy ablations summary to pilot root for immediate dashboard loading
        write_json(out / "ablations.json", abl)
        mov_report = run_movement_analysis(
            [*train, *val],
            out / "movement",
            base_dir=dataset_dir,
            backend="mock",
            horizon_ms=200,
            feature_cache_dir=cache_dir,
            min_actions_per_cell=2,
            seed=args.seed,
        )
        write_json(out / "movement_analysis.json", mov_report)
        return {
            "output": str(out),
            "bundle": str(bundle_path),
            "dataset": summary,
            "primary_metrics": ev["summary"]["primary_metrics"]["technique"],
            "ablation_count": len(abl["experiments"]),
            "movement_summary": mov_report["summary"],
        }

    if args.command == "ingest":
        existing = read_actions(args.manifest) if args.manifest.is_file() else []
        action = ingest_action(
            action_id=args.action_id,
            player_id=args.player_id,
            session_id=args.session_id,
            front_video=args.front,
            side_video=args.side,
            handedness=args.handedness,
            offset_ms=args.offset_ms,
            uncertainty_ms=args.uncertainty_ms,
            shot_type=args.shot_type,
            contact_ms=args.contact_ms,
            base_dir=_resolve_base_dir(args.manifest, None),
        )
        if any(a.action_id == action.action_id for a in existing):
            raise ValueError(f"Action {action.action_id!r} already exists in {args.manifest}")
        existing.append(action)
        write_actions(args.manifest, existing)
        return {"ingested": action.action_id, "manifest": str(args.manifest), "total_actions": len(existing)}

    if args.command == "slice-video":
        return slice_video_clip(args.source, args.output, args.start, args.end)

    if args.command == "import-cutlist":
        return import_cutlist(args.cutlist, args.output_dir, args.manifest)

    if args.command == "import-folder":
        return import_video_folder(
            args.folder,
            args.manifest,
            args.player_id,
            args.session_id,
            default_view=args.default_view,
            handedness=args.handedness,
            skill_band=args.skill_band,
            shot_type=args.shot_type,
        )

    if args.command == "split-manifest":
        return split_reviewed_manifest(
            args.manifest,
            args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    if args.command == "audit-footage":
        return audit_footage_manifest(
            args.manifest,
            args.output,
            backend=args.backend,
            enable_dino=args.enable_dino,
            yolo_weights=args.yolo_weights,
            base_dir=args.base_dir,
        )

    if args.command == "sync-check":
        actions = read_actions(args.manifest)
        reports = [check_sync_quality(a) for a in actions]
        result = {
            "actions": len(reports),
            "sync_ok_count": sum(r["sync_ok"] for r in reports),
            "reports": reports,
        }
        if args.output:
            write_json(args.output, result)
        return result

    if args.command == "check-data":
        train = read_actions(args.train)
        val = read_actions(args.val) if args.val else ()
        test = read_actions(args.test) if args.test else ()
        report = check_dataset_readiness(train, val, test, ood_k=args.ood_k)
        if args.check_reencodes:
            reencodes = detect_reencoded_duplicates(
                {"train": train, "validation": val, "test": test},
                base_dir=_resolve_base_dir(args.train, args.base_dir),
            )
            report["reencoded_duplicates"] = reencodes
            if reencodes:
                report["blockers"].append(
                    f"Detected {len(reencodes)} cross-partition near-duplicate / re-encoded video pair(s)"
                )
                report["training_ready"] = False
        return report

    if args.command == "extract":
        actions = read_actions(args.manifest)
        match = next((a for a in actions if a.action_id == args.action_id), None)
        if match is None:
            raise ValueError(f"Action {args.action_id!r} not found in {args.manifest}")
        extractor = CricketFeatureExtractor(
            backend=args.backend,
            enable_dino=args.enable_dino,
            yolo_weights=args.yolo_weights,
        )
        seq = extractor.extract(
            match,
            base_dir=_resolve_base_dir(args.manifest, None),
            horizon_ms=args.horizon_ms,
            include_post_contact=False,
        )
        arrays = {"timestamps_ms": seq.timestamps_ms}
        for name, arr in seq.modalities.items():
            arrays[f"mod__{name}"] = arr
            arrays[f"mask__{name}"] = seq.masks[name]
        atomic_write(args.output, lambda temp: np.savez_compressed(temp, **arrays))
        return {
            "action_id": match.action_id,
            "horizon_ms": args.horizon_ms,
            "effective_lead_time_ms": seq.effective_lead_time_ms,
            "steps": seq.num_steps,
            "modalities": {k: list(v.shape) for k, v in seq.modalities.items()},
            "output": str(args.output),
        }

    if args.command == "export-cvat":
        actions = read_actions(args.manifest)
        out_path = export_cvat_tasks(actions, args.output)
        return {"tasks": len(actions), "output": str(out_path)}

    if args.command == "train":
        base_dir = _resolve_base_dir(args.train, args.base_dir)
        train = read_actions(args.train)
        val = read_actions(args.val) if args.val else ()
        test = read_actions(args.test) if args.test else ()
        bundle = fit_cricket_bundle(
            train,
            val,
            test,
            base_dir=base_dir,
            backend=args.backend,
            enable_dino=args.enable_dino,
            temporal_encoder=args.temporal_encoder,
            fusion_mode=args.fusion_mode,
            enable_outcome_head=args.enable_outcome_head,
            enable_dynamics_aux_head=args.enable_full_video_aux,
            hierarchical=args.hierarchical,
            horizons_ms=HORIZONS_MS,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            ood_k=args.ood_k,
            seed=args.seed,
            device=args.device,
            feature_cache_dir=args.feature_cache,
            yolo_weights=args.yolo_weights,
        )
        saved = save_bundle(args.bundle, bundle, overwrite=args.overwrite)
        return {
            "bundle": str(saved),
            "model_version": bundle["model_version"],
            "training_references": len(bundle["references"]),
            "ood_threshold": round(bundle["ood_threshold"], 4),
            "calibrators": bundle["calibrators"]["global"],
        }

    if args.command == "evaluate":
        base_dir = _resolve_base_dir(args.manifest, args.base_dir)
        test = read_actions(args.manifest)
        predictor = CricketPredictor(args.bundle)
        report = evaluate_bundle(
            predictor,
            test,
            args.output,
            base_dir=base_dir,
            collect_telemetry=args.collect_telemetry,
            enforce_fps_floor=args.enforce_fps_floor,
            seed=args.seed,
            feature_cache_dir=args.feature_cache,
        )
        return report["summary"]

    if args.command == "ablate":
        base_dir = _resolve_base_dir(args.train, args.base_dir)
        train = read_actions(args.train)
        val = read_actions(args.val)
        if not args.validation_only and not args.test:
            raise ValueError("Supply --test or use --validation-only")
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8")) if args.protocol else {}
        if args.protocol and (not isinstance(protocol, dict) or not all(protocol.get(k) for k in
                ("horizons_ms", "primary_horizon_ms", "prediction_boundary", "stage4_rq1_decision_criteria"))):
            raise ValueError("Incomplete research protocol")
        return run_ablations(
            train,
            val,
            (),
            args.output,
            base_dir=base_dir,
            backend=args.backend,
            epochs=args.epochs,
            seed=args.seed,
            feature_cache_dir=args.feature_cache,
            yolo_weights=args.yolo_weights,
            device=args.device,
            evaluate_test=not args.validation_only,
            test_loader=None if args.validation_only else lambda: read_actions(args.test),
            enable_dino=args.enable_dino,
            protocol=protocol,
            horizons_ms=protocol.get("horizons_ms", HORIZONS_MS),
        )

    if args.command == "pilot-report":
        from .research import pilot_readiness
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
        gates = protocol["stage1_pilot_gates"]
        def limit(arg, key):
            return gates[key] if arg is None else arg
        report = compute_pilot_report(
            args.audit_file,
            min_technique_kappa=limit(args.min_tech_kappa, "min_technique_weighted_kappa"),
            min_contact_kappa=limit(args.min_contact_kappa, "min_contact_kappa"),
            min_shot_kappa=limit(args.min_shot_kappa, "min_shot_type_kappa"),
            max_median_contact_delta_ms=limit(args.max_contact_delta_ms, "max_median_contact_delta_ms"),
            max_unknown_rate=gates["max_unknown_grade_rate"],
        )
        if args.manifest is not None:
            readiness = pilot_readiness(read_actions(args.manifest), args.audit_file, protocol)
            report["planning"] = readiness
            report["sample_size_estimate"] = readiness["sample_size_estimate"]
            complete = readiness["complete_review_pairs"] == readiness["manifest_actions"]
            report["gates"]["complete_pairs"] = {"passed": complete, "value": readiness["complete_review_pairs"],
                                                 "threshold": readiness["manifest_actions"]}
            report["pilot_passed"] = report["pilot_passed"] and complete
        if args.output is not None:
            write_json(args.output, report)
        return report

    if args.command == "movement-analysis":
        base_dir = _resolve_base_dir(args.manifest, args.base_dir)
        actions = read_actions(args.manifest)
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8")) if args.protocol else {}
        movement = protocol.get("stage4_rq2_movement_criteria", {})
        boundary = protocol.get("prediction_boundary")
        if protocol and any(action.split == "test" for action in actions):
            raise ValueError("Use development actions for within-player analysis")
        return run_movement_analysis(
            actions,
            args.output,
            base_dir=base_dir,
            backend=args.backend,
            horizon_ms=args.horizon_ms or protocol.get("primary_horizon_ms", 200),
            fps_options=dict(min_fps_100ms=boundary["min_fps_for_100ms_horizon"],
                             min_fps_default=boundary["min_fps_for_200ms_plus_horizons"]) if boundary else None,
            feature_cache_dir=args.feature_cache,
            yolo_weights=args.yolo_weights,
            bundle_path=args.bundle,
            min_actions_per_cell=args.min_actions_per_cell or movement.get("min_actions_per_batter_shot", 5),
            min_distinct_grades=movement.get("min_distinct_grades_per_batter_shot", 2),
            min_qualifying_batters_per_shot_type=args.min_batters_per_shot or movement.get("min_qualifying_batters_per_shot_type", 5),
            seed=args.seed,
        )

    if args.command == "infer":
        from .video_analysis import analyze_video_clip

        predictor = CricketPredictor(args.bundle)
        out_dir = args.output.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        analysis = analyze_video_clip(
            predictor,
            action_id=args.action_id,
            player_id=args.player_id,
            session_id="S_QUERY",
            front_video=args.front,
            side_video=args.side,
            handedness=args.handedness,
            offset_ms=args.offset_ms,
            contact_ms=args.contact_ms,
            collect_telemetry=True,
            frames_output_dir=out_dir / "frames",
            plot_path=out_dir / "placement.png",
        )
        write_json(out_dir / "prediction.json", analysis["prediction"])
        write_json(out_dir / "telemetry.json", analysis["telemetry"])
        return {
            "action_id": analysis["action_id"],
            "contact_source": analysis["contact_source"],
            "contact_ms": analysis["contact_ms"],
            "shot_verdict": analysis["prediction"]["shot_verdict"],
            "shot_result": analysis["prediction"]["shot_result"],
            "good_vs_bad_score": analysis["prediction"]["good_vs_bad_score"],
            "technique": analysis["prediction"]["technique"],
            "contact": analysis["prediction"]["contact"],
            "shot_type": analysis["prediction"]["shot_type"],
            "status": analysis["prediction"]["status"],
            "output": str(out_dir),
        }

    if args.command == "auto-annotate":
        from .auto_annotate import auto_annotate_manifest

        return auto_annotate_manifest(
            args.manifest,
            args.output_manifest,
            audit_path=args.audit_file,
            backend=args.backend,
            enable_dino=args.enable_dino,
            yolo_weights=args.yolo_weights,
            base_dir=args.base_dir,
            reviewer_id=args.reviewer_id,
        )

    if args.command == "review":
        updates = {}
        if args.technique is not None:
            updates["technique_overall"] = args.technique
        if args.contact is not None:
            updates["contact_class"] = args.contact
        if args.shot_type is not None:
            updates["shot_type"] = args.shot_type
        entry = record_coach_review(
            args.audit_file,
            action_id=args.action_id,
            reviewer_id=args.reviewer_id,
            updated_labels=updates,
            rationale=args.rationale,
            status=ReviewStatus.APPROVED,
        )
        return entry.model_dump(mode="json")

    if args.command == "serve":
        import uvicorn
        import webbrowser
        from .api import create_app

        app = create_app(artifacts_dir=args.artifacts_dir, bundle_path=args.bundle)
        url = f"http://{args.host}:{args.port}/"
        print(f"PitchLab dashboard at {url}", file=sys.stderr, flush=True)
        if args.open:
            webbrowser.open(url)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return {"status": "stopped"}

    raise ValueError(f"Unknown command {args.command!r}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
