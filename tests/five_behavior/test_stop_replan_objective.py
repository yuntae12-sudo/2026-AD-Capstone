"""Recorded low-speed STOP: test repeated control, not just one feasible LP."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from autonav.environment.womd_control.control import PDMemory
from autonav.environment.womd_control.interpolation import interpolation_scope, first_knot_velocity_weights
from autonav.planning.references.sac_conditional_next import conditional_next_scope
from autonav.planning.references.sac_next_anchor import next_anchor_scope
from autonav.planning.references.sac_pd_reference import pd_reference_speed
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile, pd_response_matrices


def replay_straight_model(force_zero):
    saved = json.loads((Path(__file__).parents[1]/'fixtures/stop_replan_anchor_3146.json').read_text())
    ref = saved['reference']; envelope = ref['stop_feasibility_trial']
    velocity = np.array(saved['ego']['velocity']); speed = np.linalg.norm(velocity)
    p = dict(speed=speed, acceleration=float(np.array(saved['ego']['acceleration'])@velocity/speed),
             desired=0., first_reference=0., distance=envelope['maximum_goal_progress_m'],
             memory=PDMemory(**saved['memory']), budget=ref['generator_jerk_budget_mps3'],
             longitudinal_kp=ref['longitudinal_kp'], minimum_positions=np.array(envelope['minimum_m']),
             maximum_positions=np.array(envelope['maximum_m']), velocity_ceiling=15.)
    rows = []
    with interpolation_scope('local_five_point_v1'), next_anchor_scope(include_implicit_ceiling=True), conditional_next_scope():
        for step in range(30):
            if not force_zero:
                wanted = float(np.clip(-.8*p['speed'], -2., 1.5))
                p['first_reference'] = pd_reference_speed(p['speed'], wanted, p['memory'], longitudinal_kp=p['longitudinal_kp'])
            x = pd_bounded_profile(**p)
            if x is None:
                return step, rows
            matrices = pd_response_matrices(p['speed'], p['memory'], longitudinal_kp=p['longitudinal_kp'])
            predicted = [m[:, 0]+m[:, 1:]@x for m in matrices]
            # All predicted PD ticks stay in the same position/speed/acceleration bounds.
            assert np.min(predicted[0]) >= -1e-7
            assert np.max(predicted[0]) <= p['distance']+1e-7
            assert np.min(predicted[1]) >= -1e-7
            assert np.max(np.abs(predicted[2])) <= 5.5+1e-7
            advance, v, a = [float(m[0]) for m in predicted]
            error = float(first_knot_velocity_weights()@x)-p['speed']; old = p['memory']
            derivative = .5*old.filtered_de_v+5*(error-old.previous_e_v) if old.errors_valid else 0.
            memory = replace(old, previous_e_v=error, filtered_de_v=derivative, last_a=a,
                             errors_valid=True, applied_control_valid=True)
            rows.append((v, a, advance))
            distance = p['distance']-advance
            p = dict(p, speed=v, acceleration=a, memory=memory, distance=distance,
                     maximum_positions=np.full(30, distance))
    return None, rows


def test_forced_zero_reference_loses_replanning_feasibility():
    failed_at, rows = replay_straight_model(force_zero=True)
    assert failed_at == 3
    assert rows[-1][0] > .2


def test_existing_pd_deceleration_can_replan_below_stop_speed():
    failed_at, rows = replay_straight_model(force_zero=False)
    assert failed_at is None and len(rows) == 30
    assert 0. <= rows[-1][0] < .2
    assert all(next_[0] <= old[0]+1e-7 for old, next_ in zip(rows, rows[1:]))
