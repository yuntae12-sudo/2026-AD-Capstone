"""The optimized first speed must be the one the unchanged PD actually reads."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.planning.interpolation import BASELINE, FIVE_POINT, interpolation_scope, first_knot_velocity_weights
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile

CASES=json.loads((Path(__file__).parents[1]/'fixtures/pd_first_reference_objective.json').read_text())


def test_baseline_objective_is_unchanged_and_trial_matches_executed_derivative():
    knots=np.random.default_rng(12).normal(size=30)
    for method in (BASELINE,FIVE_POINT,BASELINE):
        with interpolation_scope(method):
            weights=first_knot_velocity_weights()
            if method==BASELINE:
                expected=np.zeros(30);expected[1]=5.
                np.testing.assert_array_equal(weights,expected)
            proposal=NS(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
                anchor_velocity_world=np.array([2.,0.]),anchor_acceleration_world=np.array([-.4,0.]),
                xy_world=np.c_[knots,np.zeros(30)])
            assert weights@knots==pytest.approx(Trajectory(proposal).evaluate(.1,1)[0],abs=1e-12)
            assert not weights.flags.writeable


@pytest.mark.parametrize('case',CASES,ids=lambda c:c['scene_id'])
def test_recorded_braking_objective_reaches_requested_pd_acceleration(case):
    detail=case['detail'];v=np.array(case['ego']['velocity']);speed=np.linalg.norm(v)
    acceleration=np.array(case['ego']['acceleration'])@v/speed
    memory=PDMemory(**case['memory']);envelope=detail.get('progress_envelope');kw={}
    if envelope:
        kw=dict(minimum_positions=np.array(envelope['minimum_m']),maximum_positions=np.array(envelope['maximum_m']))
    with interpolation_scope(FIVE_POINT):
        x=pd_bounded_profile(speed,acceleration,detail['desired_speed_mps'],
            detail['requested_first_reference_speed_mps'],detail['known_distance_m'],memory,
            detail['generator_jerk_budget_mps3'],longitudinal_kp=10.,**kw)
        assert x is not None
        p=NS(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
            anchor_velocity_world=np.array([speed,0.]),anchor_acceleration_world=np.array([acceleration,0.]),
            xy_world=np.c_[x,np.zeros(30)])
        tr=Trajectory(p)
        assert tr.evaluate(.1,1)[0]==pytest.approx(detail['requested_first_reference_speed_mps'],abs=1e-9)
        ego=Ego(p.anchor_world_xy,p.anchor_velocity_world,p.anchor_acceleration_world,True,0.,5.,2.)
        control,_=pd_control(tr,ego,memory,0,longitudinal_kp=10.)
        assert control.acceleration_mps2==pytest.approx(detail['desired_acceleration_mps2'],abs=1e-8)
        assert control.acceleration_mps2 < case['actual_control']-.15
