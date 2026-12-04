#!/usr/bin/env python3
"""Load the configured PPO policy and predict once from a native WOMD five-behavior observation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from autonav.paths import repository_root
ROOT = repository_root()
DEFAULT_CONFIG = ROOT / "configs/experiments/sac_five_behavior_v1.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="directory with state.msgpack and metadata.json")
    parser.add_argument("--scenario", required=True, type=Path, help="local raw WOMD Scenario protobuf")
    parser.add_argument("--start-frame", required=True, type=int, help="explicit original WOMD start frame")
    parser.add_argument("--configuration", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="cpu", help="PPO inference device; Waymax stays on CPU")
    parser.add_argument("--specification", type=Path, default=ROOT / "configs/ppo/five_behavior_inference.json")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    os.environ["JAX_PLATFORMS"] = "cpu" if args.platform == "cpu" else "cuda,cpu"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import tensorflow as tf

    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.decision.ppo import policy as policy_module
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.decision.ppo import networks as ppo_networks
    from autonav.planning.sac import networks as sac_networks

    tf.config.set_visible_devices([], "GPU")
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.platform)[0]
    scenario = parse_scenario(args.scenario.read_bytes())
    policy = policy_module.FiveBehaviorPolicy(args.checkpoint, specification=args.specification, device=device)
    with jax.default_device(cpu):
        environment = FiveBehaviorEnvironment(args.configuration.resolve())
        boundary = environment.reset(at_frame(scenario, args.start_frame), seed=0)
    if environment.start_frame != args.start_frame or not boundary.needs_ppo_action:
        raise ValueError("requested start frame does not produce a native PPO decision")
    observation = boundary.ppo_observation
    prediction = policy.evaluate(observation)
    print(json.dumps({
        "scene_id": scenario.scenario_id,
        "start_frame": environment.start_frame,
        "seed": 0,
        "action_names": policy.action_names,
        "action_mask": observation.action_mask.tolist(),
        "action_index": prediction.action,
        "action": policy.action_names[prediction.action],
        "logits": prediction.logits.tolist(),
        "value": prediction.value,
        "checkpoint_sha256": policy.state_sha256,
        "configuration_sha256": hashlib.sha256(args.configuration.read_bytes()).hexdigest(),
        "learner_device": str(device),
        "simulator_device": str(cpu),
        "module_paths": {
            "adapter": policy_module.__file__,
            "ppo_network": ppo_networks.__file__,
            "shared_encoder": sac_networks.__file__,
        },
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
