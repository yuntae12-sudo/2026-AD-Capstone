"""Locate repository-owned resources without importing numerical libraries.

An editable installation discovers its checkout. A wheel installation needs
AUTONAV_PROJECT_ROOT pointing at a checkout containing configs/data/outputs.
"""
import os
from pathlib import Path

ENTRYPOINT_GROUPS = {
    **dict.fromkeys(('train_ppo.py', 'smoke_ppo.py', 'train_sac_five_behavior.py', 'train_sac_hybrid_pilot.py'), 'training'),
    **dict.fromkeys(('prepare_womd20.py', 'reselect_sac_five_behavior.py', 'build_merge_manifest.py', 'build_test_dataset.py', 'freeze_test_dataset.py'), 'dataset'),
    **dict.fromkeys(('check_ppo_sac_handoff.py', 'evaluate_frozen_validation.py', 'evaluate_checkpoint_progression.py', 'evaluate_sac_policy_comparison.py'), 'evaluation'),
    **dict.fromkeys(('visualize_ppo.py', 'visualize_sac_waymax.py', 'render_sac_evaluation.py', 'render_sac_policy_comparison.py', 'render_sac_short_drive.py'), 'visualization'),
    **dict.fromkeys(('serve_sac_dashboard.py', 'update_sac_dashboard.py'), 'web'),
}

# Canonical locations of the additional Framework entrypoints (legacy paths are detection-only).
ENTRYPOINT_GROUPS.update({'check_ppo_policy.py': 'evaluation', 'evaluate_ppo_sac.py': 'evaluation'})
ENTRYPOINT_GROUPS.update({'analyze_sac_failures.py': 'diagnostics', 'analyze_sac_restart.py': 'diagnostics', 'apply_merge_v2_frozen_criteria_to_validation.py': 'dataset', 'assign_merge_v2_decision_tiers.py': 'dataset', 'audit_sac_command_feasibility.py': 'diagnostics', 'augment_merge_v2_source_front_evidence.py': 'dataset', 'benchmark_womd_control.py': 'diagnostics', 'build_merge_decision_canonical_manifest_v2.py': 'dataset', 'build_v2_target_scenario_ids.py': 'dataset', 'build_womd_scenario_proto_locator.py': 'dataset', 'classify_merge_v2_context_eligibility.py': 'dataset', 'compare_womd_checker.py': 'diagnostics', 'diagnose_sac_pd_replanning.py': 'diagnostics', 'diagnose_sac_replanning.py': 'diagnostics', 'evaluate_sac_fan_recovery.py': 'evaluation', 'evaluate_sac_models.py': 'evaluation', 'evaluate_sac_short_updates.py': 'evaluation', 'extract_merge_scenes.py': 'dataset', 'extract_merge_v2_evidence.py': 'dataset', 'fetch_womd_scenario_proto_shards.py': 'dataset', 'inspect_sac_actor_transfer.py': 'diagnostics', 'inspect_sac_behavior_contexts.py': 'diagnostics', 'inspect_sac_merge_topology.py': 'diagnostics', 'prepare_sac_fan_visualization.py': 'visualization', 'prepare_sac_five_behavior_trace.py': 'visualization', 'publish_sac_policy_comparison.py': 'web', 'rebind_sac_development_manifest.py': 'dataset', 'recompute_merge_v2_kfm_discriminability.py': 'dataset', 'register_sac_supplemental_evaluation.py': 'dataset', 'render_womd_gt_merge_rollouts.py': 'visualization', 'sac_dashboard_data.py': 'web', 'sac_five_behavior_dashboard.py': 'web', 'screen_womd_training.py': 'dataset', 'smoke_womd_control.py': 'diagnostics', 'summarize_required_proto_shards.py': 'dataset', 'validate_pd_fixed_paths.py': 'diagnostics', 'validate_sac_five_behavior_collection.py': 'diagnostics', 'validate_sac_transfer_drive.py': 'diagnostics', 'validate_womd_physical_merge_sample.py': 'diagnostics'})



# Research scripts now live under their roles; old paths are historical only.
ENTRYPOINT_GROUPS.update({
    'audit_merge_v2_decision_relevance.py': 'diagnostics',
    'audit_merge_v2_safety_geometry.py': 'diagnostics',
    'audit_sac_branch_replay.py': 'diagnostics',
    'audit_sac_collection.py': 'diagnostics',
    'audit_sac_early_moving_coverage.py': 'diagnostics',
    'audit_sac_early_moving_refresh.py': 'diagnostics',
    'audit_sac_early_moving_replay.py': 'diagnostics',
    'audit_sac_fixed_policy_continuation.py': 'diagnostics',
    'audit_sac_fixed_policy_critic.py': 'diagnostics',
    'audit_sac_provider_protected_coverage.py': 'diagnostics',
    'audit_sac_provider_protected_refresh.py': 'diagnostics',
    'audit_sac_provider_protected_replay.py': 'diagnostics',
    'audit_sac_refresh_context_continuation.py': 'diagnostics',
    'audit_sac_refresh_context_coverage.py': 'diagnostics',
    'audit_sac_refresh_context_replay.py': 'diagnostics',
    'audit_sac_refresh_replay.py': 'diagnostics',
    'audit_sac_rejection_refresh.py': 'diagnostics',
    'audit_sac_rejection_replay.py': 'diagnostics',
    'audit_sac_replay_coverage.py': 'diagnostics',
    'audit_sac_stratified_refresh.py': 'diagnostics',
    'audit_sac_stratified_replay.py': 'diagnostics',
    'audit_sac_successor_coverage.py': 'diagnostics',
    'audit_sac_successor_refresh.py': 'diagnostics',
    'audit_sac_successor_replay.py': 'diagnostics',
    'audit_sac_terminal_branch_replay.py': 'diagnostics',
    'audit_sac_terminal_continuation.py': 'diagnostics',
    'audit_sac_terminal_refresh.py': 'diagnostics',
    'audit_womd_gt_merge_v3_decision.py': 'diagnostics',
    'continue_sac_fixed_policy_critic.py': 'diagnostics',
    'continue_sac_refresh_context.py': 'diagnostics',
    'continue_sac_terminal_retention.py': 'diagnostics',
    'diagnose_sac_bellman_trace.py': 'diagnostics',
    'diagnose_sac_branch_q.py': 'diagnostics',
    'diagnose_sac_critic_generalization.py': 'diagnostics',
    'diagnose_sac_early_moving_branch_q.py': 'diagnostics',
    'diagnose_sac_early_moving_refresh.py': 'diagnostics',
    'diagnose_sac_early_moving_soft_returns.py': 'diagnostics',
    'diagnose_sac_fixed_policy_critic.py': 'diagnostics',
    'diagnose_sac_goal_retention.py': 'diagnostics',
    'diagnose_sac_online_updates.py': 'diagnostics',
    'diagnose_sac_provider_protected_branch_q.py': 'diagnostics',
    'diagnose_sac_provider_protected_refresh.py': 'diagnostics',
    'diagnose_sac_provider_protected_soft_returns.py': 'diagnostics',
    'diagnose_sac_q_values.py': 'diagnostics',
    'diagnose_sac_q_warmup.py': 'diagnostics',
    'diagnose_sac_refresh_context_branch_q.py': 'diagnostics',
    'diagnose_sac_refresh_context_soft_returns.py': 'diagnostics',
    'diagnose_sac_rejection_refresh.py': 'diagnostics',
    'diagnose_sac_soft_returns.py': 'diagnostics',
    'diagnose_sac_stratified_refresh.py': 'diagnostics',
    'diagnose_sac_successor_branch_q.py': 'diagnostics',
    'diagnose_sac_successor_refresh.py': 'diagnostics',
    'diagnose_sac_successor_soft_returns.py': 'diagnostics',
    'diagnose_sac_td_direction.py': 'diagnostics',
    'diagnose_sac_terminal_refresh.py': 'diagnostics',
    'diagnose_sac_terminal_retention.py': 'diagnostics',
    'discover_womd_onramp_review.py': 'dataset',
    'evaluate_sac_bounded_returns.py': 'evaluation',
    'evaluate_sac_critic_precision.py': 'evaluation',
    'evaluate_sac_fixed_critic_snapshots.py': 'evaluation',
    'fork_sac_warmup.py': 'diagnostics',
    'migrate_sac_stationary_rear_checkpoint.py': 'diagnostics',
    'monitor_sac_continuation.py': 'diagnostics',
    'monitor_sac_training.py': 'diagnostics',
    'observe_sac_five_behavior_timing.py': 'web',
    'pure_sac_protocol.py': 'training',
    'reconstruct_sac_diagnostic_replay.py': 'diagnostics',
    'replay_sac_failures.py': 'diagnostics',
    'revalidate_sac_evidence.py': 'evaluation',
    'revalidate_sac_manifest.py': 'dataset',
    'review_sac_capture_metrics.py': 'diagnostics',
    'run_pure_sac_experiment.py': 'training',
    'run_sac_full_experiment.py': 'training',
    'run_sac_initial_capture.py': 'diagnostics',
    'run_sac_initialization_trial.py': 'diagnostics',
    'run_sac_online.py': 'training',
    'run_sac_pipeline.py': 'training',
    'run_sac_pretraining_job.py': 'training',
    'sac_branch_reconstruction.py': 'diagnostics',
    'sac_collection_diagnostic_audit.py': 'diagnostics',
    'sac_critic_initialization.py': 'diagnostics',
    'sac_diagnostic_continuation.py': 'diagnostics',
    'sac_diagnostic_sampling.py': 'diagnostics',
    'sac_early_moving_diagnostic_audit.py': 'diagnostics',
    'sac_early_moving_refresh.py': 'diagnostics',
    'sac_experiment.py': 'training',
    'sac_failure_branches.py': 'diagnostics',
    'sac_failure_complete_path.py': 'diagnostics',
    'sac_failure_quota_extension.py': 'diagnostics',
    'sac_failure_replay.py': 'diagnostics',
    'sac_failure_rollout_budget.py': 'diagnostics',
    'sac_failure_rollouts.py': 'diagnostics',
    'sac_five_behavior.py': 'diagnostics',
    'sac_five_behavior_composition.py': 'diagnostics',
    'sac_fixed_policy_continuation.py': 'diagnostics',
    'sac_fixed_policy_critic.py': 'diagnostics',
    'sac_goal_retention_sampling.py': 'diagnostics',
    'sac_initial_state_capture.py': 'diagnostics',
    'sac_keep_progress_trial.py': 'diagnostics',
    'sac_provider_protected_diagnostic_audit.py': 'diagnostics',
    'sac_provider_protected_refresh.py': 'diagnostics',
    'sac_refresh_context_diagnostic_audit.py': 'diagnostics',
    'sac_refresh_context_provenance.py': 'diagnostics',
    'sac_refresh_context_restore.py': 'diagnostics',
    'sac_rejection_diagnostic_audit.py': 'diagnostics',
    'sac_rejection_refresh.py': 'diagnostics',
    'sac_soft_return_bounds.py': 'diagnostics',
    'sac_stratified_diagnostic_audit.py': 'diagnostics',
    'sac_stratified_refresh.py': 'diagnostics',
    'sac_successor_diagnostic_audit.py': 'diagnostics',
    'sac_successor_reconstruction.py': 'diagnostics',
    'sac_successor_refresh.py': 'diagnostics',
    'sac_target_components.py': 'diagnostics',
    'sac_terminal_refresh.py': 'diagnostics',
    'sac_terminal_retention_continuation.py': 'diagnostics',
    'sac_terminal_retention_exposure.py': 'diagnostics',
    'sac_terminal_retention_sampling.py': 'diagnostics',
    'summarize_sac_q_audit.py': 'diagnostics',
    'validate_sac_bc.py': 'evaluation',
    'validate_sac_exploration.py': 'evaluation',
    'verify_sac_early_moving_execution.py': 'diagnostics',
    'verify_sac_provider_protected_execution.py': 'diagnostics',
    'verify_sac_rejection_refresh_execution.py': 'diagnostics',
    'verify_sac_stratified_refresh_execution.py': 'diagnostics',
    'verify_sac_successor_refresh_execution.py': 'diagnostics',
    'verify_sac_terminal_refresh_execution.py': 'diagnostics',
})


def script_path(root, name):
    """Canonical source/CLI path for a repository-owned script basename."""
    return Path(root) / "scripts" / ENTRYPOINT_GROUPS.get(name, "") / name


def entrypoint_paths(root, name):
    """Exact process identities, including retired paths for already running jobs."""
    root = Path(root).resolve()
    paths = {root / 'scripts' / name}
    if name in ENTRYPOINT_GROUPS:
        paths.add(root / 'scripts' / ENTRYPOINT_GROUPS[name] / name)
    paths.add(root / 'outputs/compatibility/7bdb0cbb7926d5868f246b4369dcecbc25acf589/scripts' / name)
    for snapshot in (root / 'outputs/compatibility').glob('*'):
        if (len(snapshot.name) == 40 and all(c in '0123456789abcdef' for c in snapshot.name)
                and (snapshot / '.git').exists()):
            paths.add(snapshot / 'scripts' / name)
            if name in ENTRYPOINT_GROUPS:
                paths.add(snapshot / 'scripts' / ENTRYPOINT_GROUPS[name] / name)
        digest = snapshot.name.removeprefix('checkpoint-')
        if (len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
                and (snapshot / 'source-reconstruction.json').is_file()):
            paths.add(snapshot / 'scripts' / name)
    return paths


def repository_root():
    configured = os.environ.get("AUTONAV_PROJECT_ROOT")
    candidates = [Path(configured).expanduser().resolve()] if configured else Path(__file__).resolve().parents
    for candidate in candidates:
        if (candidate / "configs/contracts/planning_v3.json").is_file() and (candidate / "requirements.txt").is_file():
            return candidate
    raise RuntimeError("Project resources missing; set AUTONAV_PROJECT_ROOT to the project checkout")
