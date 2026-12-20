# Software verification

The revised code passed 60 Python tests and 11 dashboard tests. The end-to-end run used the deterministic mock backend. Coverage included schema validation, monotonic sync, bitwise cutoff perturbation, split leakage, missing inputs, training, model reload, multi-horizon evaluation, ablations, FastAPI, annotation and dashboard behavior. Two additional tests verify the optional grade-error loss for missing labels. Three tests cover preserving reviews, rejecting invalid impact intervals and masking disputed shots.

Both real-run scripts passed Bash syntax checks. An attempted launch with the existing holdout output directory stopped before model execution. The initial diagnostic used nine CPU fits. The hierarchy study added 12 CPU fits, two transfer models and GPU feature extraction on 15 new clips. The holdout stayed closed.

## Reproduce from the project root

~~~powershell
python -m unittest discover -s tests -v
npm.cmd run test:ui
~~~

## Python tests

- test_env_var_annotation_manifest_resolution
- test_fastapi_annotation_endpoints_playback_and_security
- test_import_cvat_annotations_tracks_and_events
- test_playback_allows_sibling_relative_paths_and_blocks_escape
- test_queue_save_and_multi_reviewer_agreement_functions
- test_conditioning_and_masks
- test_missing
- test_never_read_cutoff_frame
- test_strict_horizon
- test_ambiguous
- test_contact_track
- test_history
- test_player_matches
- test_audit_metrics_inspection_frames_and_failure_isolation
- test_auto_annotate_manifest_mock_pipeline
- test_five_new_cli_subcommands_end_to_end
- test_setup_real_wsl_script_updated_for_cricketlab
- test_import_csv_paired_and_single_view_and_jsonl_upsert
- test_pairs_front_and_side_and_handles_standalone_clips
- test_slice_preserves_fps_and_dimensions
- test_slice_validation_errors
- test_filters_approved_usable_and_enforces_player_disjoint_splits
- test_inter_rater_kappa_and_audit
- test_invalid_action_rejected
- test_rubric_and_schema_export
- test_bat_association_overrides_foreground_bowler_and_masks_gaps
- test_dino_similarity_preserves_camera_gaps
- test_missing_side_camera_sets_explicit_mask_and_warning
- test_ood_threshold_accounts_for_validation_shift
- test_player_and_checksum_leakage_detected
- test_real_detector_obb_geometry_and_multi_weight_validation
- test_bit_for_bit_causality_under_future_frame_corruption
- test_precontact_slicer_never_includes_contact_or_future
- test_sync_monotonicity_and_warnings
- test_temporal_encoders_strictly_causal_at_tensor_level
- test_unknown_contact_never_scores_full_clip
- test_full_pipeline_bundle_reload_ablations_and_api
- test_all_unknown_gives_differentiable_zero
- test_unknown_grades_are_masked
- test_bundle_round_trip
- test_missing_and_all_good
- test_probabilities_and_loss
- test_all_withheld_has_no_accepted_metrics
- test_audit_reimport_and_agreement_planning
- test_missing_prediction_rows_cannot_inflate_coverage
- test_shot_families_cannot_pool_past_count_gate
- test_validation_only_never_opens_test
- test_blind_review_preserves_manifest_and_generates_pilot_report
- test_contact_interval_uses_earliest_plausible_boundary_bit_for_bit
- test_unreferenced_misses_counted_and_excluded
- test_audit_reports_track_continuity_gaps
- test_mae_confusion_abstentions_and_paired_common_action_ci
- test_detects_mirrored_duplicate_and_handedness_conflict
- test_detects_reencoded_cross_partition_duplicate
- test_full_video_dynamics_aux_training_remains_strictly_causal_at_inference
- test_run_movement_analysis_end_to_end_on_synthetic_videos
- test_separates_baseline_style_from_within_batter_deviation_and_flags_sparse
- test_existing_review_history_is_preserved
- test_invalid_and_disjoint_timing
- test_unknown_shot_does_not_become_other_or_reviewer_a

## Dashboard tests

- PitchLab UI formatting and verdict badges
- PitchLab HTML includes multi-horizon, ablation, dual-camera upload, and studio containers
- PitchLab HTML includes Annotation nav tab and Manual Annotation Studio elements
- Manual Annotation Studio helpers preserve unknown labels and nullable events
- Withhold scores when a prediction abstains or is unavailable
- Batting result handles legacy scores and respects abstention
- Coach approval counts exclude the automated draft reviewer
- PitchLab dashboard branding and overlay contracts remain consistent
- Low support or near ties leave the forecast open
- Research prototype UI preserves acceptable grade, blinded review, intervals, and benchmark containers
- selected horizon hides later frames and rolling grades
