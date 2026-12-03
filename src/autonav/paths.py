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


def entrypoint_paths(root, name):
    """Exact supported executable paths, not a basename-only process match."""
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
