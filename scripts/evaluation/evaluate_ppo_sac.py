#!/usr/bin/env python3
"""Prepare or run frozen PPO+SAC development validation (never train)."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--configuration", type=Path, default=Path("configs/evaluation/ppo_sac.json"))
    parser.add_argument("--manifest", type=Path, help="override the manifest in --configuration")
    parser.add_argument("--ppo-checkpoint", type=Path, help="override the PPO checkpoint in --configuration")
    parser.add_argument("--sac-checkpoint", type=Path, help="override the SAC checkpoint in --configuration")
    parser.add_argument("--scene-paths", type=Path, help="PPO panel scene_id to local raw .pb paths JSON; hashes still required")
    parser.add_argument("--diagnostic-plan", type=Path, help="explicit paired behavior cases; forced actions are reported separately")
    parser.add_argument("--inspect-initial", action="store_true", help="prepare only: audit native reset masks/PPO predictions without driving")
    parser.add_argument("--current-lane-bounds-trial", action="store_true", default=None,
                        help="explicit KEEP/FOLLOW front/rear generation comparison; safety and model weights unchanged")
    parser.add_argument("--limit", type=int, default=0, help="first N distinct scene/start conditions; 0 uses all")
    parser.add_argument("--max-ticks", type=int, default=0, help="diagnostic budget; 0 uses natural horizon; budget exits are not completed episodes")
    parser.add_argument('--minimum-sweep-interval',type=float,choices=(.001,.002),default=None,
                        help='override recorded sweep support; configuration value or 2ms, geometry/physics unchanged')
    parser.add_argument('--footprint-refinement-trial',action='store_true',default=None,help='opt-in candidate footprint refinement; safety limits unchanged')
    parser.add_argument("--output", type=Path, required=True, help="new directory, never overwrites a previous run")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.max_ticks < 0 or args.output.exists() or args.output.is_symlink():
        parser.error("nonnegative budgets and a fresh output directory are required")
    if args.inspect_initial and args.command != 'prepare':
        parser.error('--inspect-initial requires prepare; it does not run episodes')
    from autonav.io import read_json, write_json
    from autonav.paths import repository_root
    root = repository_root()
    if not args.configuration.is_absolute():
        args.configuration = root / args.configuration
    config = read_json(args.configuration)
    # Explicit CLI paths retain their usual caller-CWD interpretation. Defaults
    # in the shared configuration are repository-relative, including outside CWD.
    for name in ('manifest', 'ppo_checkpoint', 'sac_checkpoint'):
        if getattr(args, name) is None:
            value = config.get(name)
            if not isinstance(value, str) or not value.strip():
                parser.error(f'--configuration must provide {name}, or pass --{name.replace("_", "-")}')
            setattr(args, name, root / value)
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from autonav.evaluation.ppo_sac import prepare, run
    plan = prepare(args.configuration, args.manifest, args.ppo_checkpoint, args.sac_checkpoint,
                   scene_paths=args.scene_paths, limit=args.limit, diagnostic_plan=args.diagnostic_plan,
                   current_lane_bounds_trial=args.current_lane_bounds_trial,
                   minimum_sweep_interval_s=args.minimum_sweep_interval,footprint_refinement=args.footprint_refinement_trial)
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
