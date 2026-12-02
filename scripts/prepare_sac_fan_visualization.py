#!/usr/bin/env python3
"""Enrich a captured fan comparison without training or rerunning Waymax."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.visualization.sac_fan import annotate_fan_episode
from src.visualization.sac_rollout import require_paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "episode", "selections", "configuration", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--baseline-label", default="Original SAC mean / 10,000 updates")
    p.add_argument("--candidate-label")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    read = lambda path: json.loads(path.read_text())
    baseline = read(args.baseline)
    baseline["label"] = args.baseline_label
    config = read(args.configuration)
    fan = annotate_fan_episode(read(args.episode), read(args.selections), config)
    fan["label"] = ("SAC + fan7 + kinematic restart (hybrid)" if config.get("low_speed_restart")
                    else "Same SAC + 7 fan candidates / first valid selected")
    if args.candidate_label:
        fan["label"] = args.candidate_label
    require_paired([baseline, fan])
    evidence = dict(
        status="CAPTURED", qualified=False, scope="SAVED_SEVEN_FAN_CANDIDATE_VISUALIZATION",
        seed=fan["seed"], episodes=[baseline, fan],
        selection_rule="nearest_first_valid_not_q_optimal",
        source_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (args.baseline, args.episode, args.selections, args.configuration)},
        note="Geometry is captured or reconstructed from saved fan offsets. Untested candidates stay untested. No new rollouts, learning, or performance claims.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output=str(args.output), candidate_frames=len(fan["frames"]) - 1)))


if __name__ == "__main__":
    main()
