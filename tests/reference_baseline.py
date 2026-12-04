"""Capture deterministic reference/PD behavior before a structural refactor.

Run as ``python -m tests.reference_baseline --output <new.json>``; pass
``--compare <before.json>`` after refactoring. This is a synthetic regression
probe with prescribed raw actions, not learned-policy performance evidence.
Never overwrite the original capture when the implementation changes.
"""
import argparse
from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path

import numpy as np

from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.planning.fan.configuration import command_selector
from autonav.planning.sac.policy import proposal_from_action
from tests.five_behavior.scenes import scene


CONFIG = Path('configs/experiments/sac_five_behavior_preppo_candidate_20261202.json')


def plain(value, episode_uid):
    """Exclude wall-clock timing and normalize only the random episode ID."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return plain(value.tolist(), episode_uid)
    if isinstance(value, np.generic):
        return plain(value.item(), episode_uid)
    if isinstance(value, dict):
        return {str(k): plain(v, episode_uid) for k, v in value.items()
                if k not in ('check_s', 'residual_projection_seconds')}
    if isinstance(value, (tuple, list)):
        return [plain(v, episode_uid) for v in value]
    if isinstance(value, str):
        return value.replace(episode_uid, '<episode>')
    return value


def capture():
    config = json.loads(CONFIG.read_text())
    paths = [CONFIG, Path(config['environment_configuration']), Path(config['selector_configuration'])]
    selector_config = json.loads(paths[2].read_text())
    report = dict(
        scope='SYNTHETIC_FIXED_ACTION_REGRESSION_NOT_MODEL_OR_DRIVING_QUALIFICATION',
        seed=0, configurations={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        cases=[],
    )
    for mode in Maneuver:
        e = FiveBehaviorEnvironment(paths[1])
        proto = scene()
        e.reset(proto)
        if mode == Maneuver.STOP:
            e.set_stop_goal(np.array([20., 0., 0.]))
        receipt, boundary = e.select(mode, e.token)
        assert receipt.accepted, (mode, receipt)
        uid = e.token.episode_uid
        selector = command_selector(selector_config)
        rng = np.random.default_rng(0)
        case = dict(mode=mode.name, scenario_sha256=hashlib.sha256(
            proto.SerializeToString(deterministic=True)).hexdigest(), steps=[])
        for tick in range(6):
            observation = observation_tensors(boundary.sac_observation)
            before = plain(dict(ego=e.ego, memory=e.memory, command=e.command, feedback=e.feedback), uid)
            raw = np.zeros((30, 2)) if tick % 2 == 0 else rng.normal(0., .001, (30, 2))
            proposal = selected = detail = None
            if boundary.needs_sac_action:
                proposal = proposal_from_action(e, e.token, raw)
                selected, detail = selector.select(e, e.token, proposal)
                result, boundary = e.step_waypoints(selected, e.token)
            else:
                result, boundary = e.step_forced(e.token)
            row = dict(before=before, observation=observation, prescribed_raw_u=raw,
                       original=proposal, selected=selected, selector=detail,
                       actual_control=result.actual_control, check=result.check_result,
                       source=result.source, terminated=result.terminated, truncated=result.truncated,
                       executed_command=result.executed_command_snapshot,
                       attempts=result.attempts, event_flags=result.event_flags,
                       tracking_error=result.tracking_error, terminal_reason=result.terminal_reason,
                       after=dict(ego=e.ego, memory=e.memory, command=e.command, feedback=e.feedback),
                       next_observation=observation_tensors(boundary.sac_observation),
                       needs_sac_action=boundary.needs_sac_action,
                       needs_ppo_action=boundary.needs_ppo_action)
            case['steps'].append(plain(row, uid))
            if boundary.terminated or boundary.truncated:
                break
        report['cases'].append(case)
    return report


def observation_tensors(core):
    return {name: dict(getattr(core, name)) for name in ('features', 'field_masks', 'item_masks')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; preserve the original evidence')
    report = capture()
    encoded = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(encoded)
    if args.compare:
        expected = json.loads(args.compare.read_text())
        if expected != report:
            raise SystemExit('MISMATCH: inspect both captures; do not update the baseline to hide changes')
    print(json.dumps(dict(cases=len(report['cases']), steps=sum(len(c['steps']) for c in report['cases']),
                          sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                          comparison='EXACT_MATCH' if args.compare else 'CAPTURED')))


if __name__ == '__main__':
    main()
