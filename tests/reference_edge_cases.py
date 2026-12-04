"""Fixed-state reference probes, including recorded failures and state transitions.

Use --output for a fresh capture and --compare for exact before/after comparison.
These synthetic and recorded-anchor probes are not a driving performance test.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from autonav.contracts.control import PDMemory
from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.planning.fan.configuration import command_selector
from autonav.planning.interpolation import interpolation_scope
from autonav.planning.sac.policy import proposal_from_action
from autonav.planning.trajectory import Trajectory
from tests.five_behavior.scenes import scene
from tests.reference_baseline import CONFIG, plain


def capture():
    config = json.loads(CONFIG.read_text())
    settings = json.loads(Path(config['selector_configuration']).read_text())
    rows = []
    for mode in Maneuver:
        native = FiveBehaviorEnvironment(config['environment_configuration'])
        native.reset(scene())
        if mode == Maneuver.STOP:
            native.set_stop_goal(np.array([20., 0., 0.]), reasons=('traffic',))
        receipt, _ = native.select(mode, native.token)
        assert receipt.accepted
        for speed in (0., .005, .5, 1.5, 5., 12.):
            for traffic in ('clear', 'approaching_rear', 'blocked_front'):
                selector = command_selector(settings)
                root = selector.restart
                while hasattr(root, 'reference'):
                    root = root.reference
                ego = replace(native.ego, velocity=np.array([speed, 0.]), acceleration=np.zeros(2))
                other = replace(ego, position=ego.position+np.array([-14. if traffic == 'approaching_rear' else 8., 0.]),
                                velocity=np.array([speed+3. if traffic == 'approaching_rear' else 0., 0.]))
                objects = [] if traffic == 'clear' else [other]
                e = NS(ego=ego, route=native.route, target_route=native.target_route,
                       token=native.token, episode_uid=native.episode_uid, tick=native.tick,
                       command=native.command, memory=PDMemory(), settings=native.settings,
                       longitudinal_kp=native.longitudinal_kp, stop_reasons=native.stop_reasons,
                       target_cache=native.target_cache, target_last_tick=native.target_last_tick,
                       _check_objects=lambda: objects, _map_stops=lambda: [],
                       planning_anchor=lambda _: ego, _trajectory=Trajectory)
                original = proposal_from_action(e, e.token, np.zeros((30, 2)))
                e.proposal_from_world = lambda *args, **kwargs: SACPlanningEnvironment.proposal_from_world(e, *args, **kwargs)
                # Exercise the public reference, without changing any safety limit.
                with interpolation_scope(native.interpolation_method):
                    proposal, detail = root.center(e, e.token, original)
                    continuation = []
                    if mode in (Maneuver.KEEP, Maneuver.FOLLOW):
                        root.lateral_recovery_route = (e.token.episode_uid, e.route.route_id)
                        e.target_route = e.route
                        continued, evidence = root.center(e, e.token, original)
                        continuation.append(dict(proposal=continued, detail=evidence))
                rows.append(plain(dict(mode=mode.name, speed=speed, traffic=traffic,
                                       proposal=proposal, detail=detail, continuation=continuation), e.episode_uid))

    # Recorded STOP footprint overshoot and static next-anchor feasibility.
    from tests.five_behavior.test_stop_reference_refinement import recorded_case
    from autonav.planning.references.sac_pd_reference_v30 import reference_stop_excess, virtual_stop_excess
    from tests.five_behavior.test_next_anchor import CASES, parameters, next_parameters
    from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
    from autonav.planning.references.sac_next_anchor import next_anchor_scope
    data, e, proposal = recorded_case()
    with interpolation_scope(data['interpolation_method']):
        rows.append(dict(recorded_stop=dict(reference_excess=reference_stop_excess(e, proposal),
                                           virtual_excess=virtual_stop_excess(e, proposal))))
    with interpolation_scope('local_five_point_v1'):
        for case in CASES:
            p = parameters(case)
            old = pd_bounded_profile(**p)
            with next_anchor_scope():
                guarded = pd_bounded_profile(**p)
            rows.append(plain(dict(recorded_tick=case['tick'], old=old, guarded=guarded,
                                   next_old=pd_bounded_profile(**next_parameters(p, old)),
                                   next_guarded=pd_bounded_profile(**next_parameters(p, guarded))), '<unused>'))

    # Exercise actual HOLD/release/KEEP transition through the full current selector.
    e = FiveBehaviorEnvironment(config['environment_configuration'])
    e.reset(scene(stopped=True))
    e.set_stop_goal(np.r_[e.ego.position, 0.], reasons=('external',), resume=Maneuver.KEEP)
    _, b = e.select(Maneuver.STOP, e.token)
    selector = command_selector(settings)
    for i in range(e.settings['completion_dwell_ticks']+7):
        if i == e.settings['completion_dwell_ticks']:
            e.clear_stop_reason('external')
        detail = None
        if b.needs_sac_action:
            p = proposal_from_action(e, e.token, np.zeros((30, 2)))
            p, detail = selector.select(e, e.token, p)
            result, b = e.step_waypoints(p, e.token)
        else:
            result, b = e.step_forced(e.token)
        rows.append(plain(dict(hold_tick=i, control=result.actual_control, source=result.source,
                               feedback=e.feedback, command=e.command, ego=e.ego, memory=e.memory,
                               detail=detail, needs_sac=b.needs_sac_action), e.episode_uid))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('preserve the existing capture')
    rows = capture()
    with args.output.open('x') as f:
        json.dump(rows, f, sort_keys=True, indent=2, allow_nan=False)
    if args.compare and rows != json.loads(args.compare.read_text()):
        raise SystemExit('MISMATCH')
    print(json.dumps(dict(rows=len(rows), comparison='EXACT_MATCH' if args.compare else 'CAPTURED')))


if __name__ == '__main__':
    main()
