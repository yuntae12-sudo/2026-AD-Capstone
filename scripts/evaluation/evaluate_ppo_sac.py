#!/usr/bin/env python3
"""Prepare or run frozen PPO+SAC development validation (never train)."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--configuration", type=Path, default=Path("configs/experiments/ppo_sac_development.json"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json"))
    parser.add_argument("--ppo-checkpoint", type=Path, default=Path("outputs/deliveries/ppo_best021_20261204/package/checkpoint"))
    parser.add_argument("--sac-checkpoint", type=Path, default=Path("outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000"))
    parser.add_argument("--scene-paths", type=Path, help="PPO panel scene_id to local raw .pb paths JSON; hashes still required")
    parser.add_argument("--diagnostic-plan", type=Path, help="explicit paired behavior cases; forced actions are reported separately")
    parser.add_argument("--inspect-initial", action="store_true", help="prepare only: audit native reset masks/PPO predictions without driving")
    parser.add_argument("--limit", type=int, default=0, help="first N distinct scene/start conditions; 0 uses all")
    parser.add_argument("--max-ticks", type=int, default=0, help="diagnostic budget; 0 uses natural horizon; budget exits are not completed episodes")
    parser.add_argument("--output", type=Path, required=True, help="new directory, never overwrites a previous run")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.max_ticks < 0 or args.output.exists() or args.output.is_symlink():
        parser.error("nonnegative budgets and a fresh output directory are required")
    if args.inspect_initial and args.command != 'prepare':
        parser.error('--inspect-initial requires prepare; it does not run episodes')
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from autonav.evaluation.ppo_sac import prepare, run
    from autonav.io import write_json
    plan = prepare(args.configuration, args.manifest, args.ppo_checkpoint, args.sac_checkpoint,
                   scene_paths=args.scene_paths, limit=args.limit, diagnostic_plan=args.diagnostic_plan)
    if args.command == "prepare":
        if args.inspect_initial:
            import tensorflow as tf
            tf.config.set_visible_devices([], "GPU")
            from autonav.evaluation.ppo_sac import inspect_initial_observations
            plan['initial_observation_audit'] = inspect_initial_observations(plan)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "report.json", plan)
    else:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        plan = run(plan, args.output, max_ticks=args.max_ticks)
    print(plan["status"], plan["denominator"], args.output / "report.json")


if __name__ == "__main__":
    main()
