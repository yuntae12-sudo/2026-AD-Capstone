"""Locate repository-owned resources without importing numerical libraries.

An editable installation discovers its checkout. A wheel installation needs
AUTONAV_PROJECT_ROOT pointing at a checkout containing configs/data/outputs.
"""
import os
from pathlib import Path

# Current script locations only. Retired paths are read from the source history for process identification.
ENTRYPOINT_GROUPS = {
    "update_inventory.py": "maintenance",
    "audit_sac_branch_replay.py": "diagnostics",
    "audit_sac_collection.py": "diagnostics",
    "audit_sac_command_feasibility.py": "diagnostics",
    "audit_sac_fixed_policy_continuation.py": "diagnostics",
    "audit_sac_fixed_policy_critic.py": "diagnostics",
    "benchmark_womd_control.py": "diagnostics",
    "build_womd_scenario_proto_locator.py": "dataset",
    "check_ppo_policy.py": "evaluation",
    "check_ppo_sac_handoff.py": "evaluation",
    "compare_womd_checker.py": "diagnostics",
    "discover_womd_onramp_review.py": "dataset",
    "evaluate_ppo_sac.py": "evaluation",
    "evaluate_asmc_pd.py": "evaluation",
    "replay_ppo_failure.py": "evaluation",
    "evaluate_sac_bounded_returns.py": "evaluation",
    "evaluate_sac_critic_precision.py": "evaluation",
    "evaluate_sac_fixed_critic_snapshots.py": "evaluation",
    "evaluate_sac_policy_comparison.py": "evaluation",
    "fetch_womd_scenario_proto_shards.py": "dataset",
    "inspect_sac_actor_transfer.py": "diagnostics",
    "inspect_sac_behavior_contexts.py": "diagnostics",
    "inspect_sac_merge_topology.py": "diagnostics",
    "legacy_runtime.py": "compat",
    "observe_sac_five_behavior_timing.py": "web",
    "prepare_sac_fan_visualization.py": "visualization",
    "prepare_sac_five_behavior_trace.py": "visualization",
    "prepare_womd20.py": "dataset",
    "publish_sac_policy_comparison.py": "web",
    "rebind_sac_development_manifest.py": "dataset",
    "register_sac_supplemental_evaluation.py": "dataset",
    "render_sac_evaluation.py": "visualization",
    "render_sac_policy_comparison.py": "visualization",
    "render_sac_short_drive.py": "visualization",
    "render_womd_gt_merge_rollouts.py": "visualization",
    "reselect_sac_five_behavior.py": "dataset",
    "review_sac_capture_metrics.py": "diagnostics",
    "sac_dashboard_data.py": "web",
    "sac_five_behavior_composition.py": "diagnostics",
    "sac_five_behavior_dashboard.py": "web",
    "screen_womd_training.py": "dataset",
    "serve_sac_dashboard.py": "web",
    "smoke_womd_control.py": "diagnostics",
    "summarize_sac_q_audit.py": "diagnostics",
    "train_sac_five_behavior.py": "training",
    "train_ppo_sac.py": "training",
    "update_sac_dashboard.py": "web",
    "validate_pd_fixed_paths.py": "diagnostics",
    "validate_sac_five_behavior_collection.py": "diagnostics",
    "validate_sac_transfer_drive.py": "diagnostics",
    "validate_womd_physical_merge_sample.py": "diagnostics"
}


def _historical_groups(root, name):
    import json
    history = Path(root) / "experiments/historical.json"
    if not history.is_file():
        return set()
    return {str(Path(f["path"]).parent.relative_to("scripts"))
            for r in json.loads(history.read_text())["records"] for f in r["files"]
            if f["path"].startswith("scripts/") and Path(f["path"]).name == name}


def script_path(root, name):
    """Canonical source/CLI path for a repository-owned script basename."""
    return Path(root) / "scripts" / ENTRYPOINT_GROUPS.get(name, "") / name


def entrypoint_paths(root, name):
    """Exact process identities, including retired paths for already running jobs."""
    root = Path(root).resolve()
    paths = {root / 'scripts' / name}
    groups = _historical_groups(root, name)
    if name in ENTRYPOINT_GROUPS:
        groups.add(ENTRYPOINT_GROUPS[name])
    paths.update(root / 'scripts' / group / name for group in groups)
    paths.add(root / 'outputs/compatibility/7bdb0cbb7926d5868f246b4369dcecbc25acf589/scripts' / name)
    for snapshot in (root / 'outputs/compatibility').glob('*'):
        if (len(snapshot.name) == 40 and all(c in '0123456789abcdef' for c in snapshot.name)
                and (snapshot / '.git').exists()):
            paths.add(snapshot / 'scripts' / name)
            paths.update(snapshot / 'scripts' / group / name for group in groups)
        digest = snapshot.name.removeprefix('checkpoint-')
        if (len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
                and (snapshot / 'source-reconstruction.json').is_file()):
            paths.add(snapshot / 'scripts' / name)
    return paths


def repository_root():
    configured = os.environ.get("AUTONAV_PROJECT_ROOT")
    candidates = [Path(configured).expanduser().resolve()] if configured else Path(__file__).resolve().parents
    for candidate in candidates:
        if (candidate / "configs/contracts/driving.json").is_file() and (candidate / "requirements.txt").is_file():
            return candidate
    raise RuntimeError("Project resources missing; set AUTONAV_PROJECT_ROOT to the project checkout")
