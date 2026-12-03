"""Actual observed STOP anchors that formerly made the next LP infeasible."""
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from autonav.environment.womd_control.control import PDMemory
from autonav.environment.womd_control.interpolation import interpolation_scope, first_knot_velocity_weights
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile, pd_response_matrices
from autonav.planning.references.sac_next_anchor import next_anchor_scope

CASES=json.loads((Path(__file__).parents[1]/'fixtures/stop_next_anchor_13aa.json').read_text())

def parameters(case):
    ego=case['ego'];detail=case['reference'];ev=detail['stop_feasibility_trial']
    speed=np.linalg.norm(ego['velocity'])
    forward=np.array(ego['velocity'])/speed if speed>=.01 else np.array([np.cos(ego['yaw']),np.sin(ego['yaw'])])
    return dict(speed=speed,acceleration=float(np.array(ego['acceleration'])@forward),
        desired=detail['desired_speed_mps'],first_reference=ev['requested_first_reference_mps'],
        distance=ev['maximum_goal_progress_m'],memory=PDMemory(**case['memory']),budget=18.5,
        longitudinal_kp=10.,minimum_positions=ev['minimum_m'],maximum_positions=ev['maximum_m'],velocity_ceiling=15.)

def next_parameters(p,profile):
    position,speed,acceleration=[float(m[0,0]+m[0,1:]@profile) for m in
        pd_response_matrices(p['speed'],p['memory'],longitudinal_kp=p['longitudinal_kp'])]
    old=p['memory'];error=float(first_knot_velocity_weights()@profile)-p['speed']
    derivative=.5*old.filtered_de_v+5*(error-old.previous_e_v) if old.errors_valid else 0.
    memory=replace(old,previous_e_v=error,filtered_de_v=derivative,last_a=acceleration,
                   errors_valid=True,applied_control_valid=True)
    distance=p['distance']-position
    return dict(p,speed=speed,acceleration=acceleration,memory=memory,distance=distance,
                minimum_positions=np.zeros(30),maximum_positions=np.full(30,distance))

@pytest.mark.parametrize('case',CASES,ids=lambda c:str(c['tick']))
def test_next_anchor_has_a_feasible_jerk_bounded_reference(case):
    with interpolation_scope('local_five_point_v1'):
        p=parameters(case)
        old=pd_bounded_profile(**p)
        assert old is not None and pd_bounded_profile(**next_parameters(p,old)) is None
        with next_anchor_scope():
            new=pd_bounded_profile(**p)
        assert new is not None and new.shape==(30,)
        assert pd_bounded_profile(**next_parameters(p,new)) is not None
        # Leaving the option restores the original solve, without changing PD.
        np.testing.assert_allclose(pd_bounded_profile(**p),old,atol=1e-9)

def test_moving_envelope_is_not_misrepresented_as_static():
    with interpolation_scope('local_five_point_v1'):
        p=parameters(CASES[0]);p['maximum_positions']=np.linspace(p['distance']*.8,p['distance'],30)
        baseline=pd_bounded_profile(**p)
        with next_anchor_scope():
            guarded=pd_bounded_profile(**p)
        assert baseline is not None
        np.testing.assert_array_equal(guarded,baseline)


def test_map_end_implicit_velocity_bound_keeps_next_pd_state_feasible():
    case=json.loads((Path(__file__).parents[1]/'fixtures/map_next_anchor_stop58740.json').read_text())
    v=np.asarray(case['ego']['velocity']);speed=np.linalg.norm(v)
    p=dict(speed=speed,acceleration=float(np.asarray(case['ego']['acceleration'])@v/speed),
           desired=.5,first_reference=case['first_reference'],distance=case['remaining'],
           memory=PDMemory(**case['memory']),budget=4.,longitudinal_kp=10.)
    with interpolation_scope('local_five_point_v1'):
        old=pd_bounded_profile(**p)
        assert old is not None and pd_bounded_profile(**next_parameters(p,old)) is None
        with next_anchor_scope():
            np.testing.assert_array_equal(pd_bounded_profile(**p),old)
        with next_anchor_scope(include_implicit_ceiling=True):
            # Nested legacy scope cannot silently switch the stronger check off.
            with next_anchor_scope():new=pd_bounded_profile(**p)
        assert new is not None
        assert pd_bounded_profile(**next_parameters(p,new)) is not None
