import numpy as np
import pytest
from autonav.planning.references.sac_command_reference_v2 import longitudinal_profile
from autonav.planning.references.lateral import spatial_residual
from autonav.planning.references.longitudinal import stop_approach_speed
from autonav.planning.fan.sac_fan_restart import _profile_matrices
from autonav.planning.trajectory import Trajectory
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from tests.environment.test_womd_control import scene


def test_launch_profile_bounds_whole_interpolant_not_only_knots():
    p=longitudinal_profile(0.,0.,10.,54.)
    assert p is not None and p[1]>.01
    bounds=_profile_matrices()@np.r_[0.,0.,p]
    assert bounds[:150].min()>=-1e-7
    assert abs(bounds[150:270]).max()<=5.5+1e-7
    assert abs(bounds[270:]).max()<=18.+1e-7
    assert np.all((p>=0)&(p<=54))


def test_infeasible_stop_is_reported_not_returned_as_safe():
    assert longitudinal_profile(14.,0.,10.,5.) is None


def test_decelerating_from_positive_acceleration_needs_physical_speed_headroom():
    assert longitudinal_profile(.257,.035,.25,50.) is None
    p=longitudinal_profile(.257,.035,.25,50.,velocity_headroom=.0106125)
    assert p is not None
    bounds=_profile_matrices()@np.r_[.257,.035,p]
    assert bounds[:150].max()<=.2676125+1e-7
    assert bounds[:150].min()>=-1e-7
    assert abs(bounds[270:]).max()<=18.+1e-7


def test_small_lateral_residual_at_rest_passes_only_after_spatial_shaping():
    proto=scene()
    for i,track in enumerate(proto.tracks):
        for state in track.states:
            state.center_x=0. if i==0 else 80.
            state.velocity_x=state.velocity_y=0.
    e=SACPlanningEnvironment();e.reset(proto)
    p=longitudinal_profile(0.,0.,10.,54.)
    points=np.c_[p,np.zeros(30)]+e.ego.position
    residual=np.c_[np.zeros(30),np.arange(1,31)*3e-5]
    raw=e.proposal_from_world(points+residual,e.token)
    original_check=e._check(Trajectory(raw),e._check_objects())
    assert not original_check.valid and 'curvature' in original_check.violations
    shaped=spatial_residual(residual,points,e.ego)
    check=e._check(Trajectory(e.proposal_from_world(points+shaped,e.token)),e._check_objects())
    assert check.valid,check
    np.testing.assert_array_equal(raw.xy_world,points+residual)
    from dataclasses import replace
    moving=replace(e.ego,velocity=np.array([2.,0.]))
    np.testing.assert_allclose(spatial_residual(residual,points,moving),residual)


def test_stop_approach_accounts_for_lead_but_not_adjacent_or_rear_vehicles():
    from types import SimpleNamespace as NS
    from dataclasses import replace
    from autonav.contracts.control import Ego
    ego=Ego(np.array([10.,0.]),np.zeros(2),np.zeros(2),True,0.,4.,2.)
    e=NS(ego=ego,route=NS(center=np.array([[0.,0.],[100.,0.]]),speed_limit=lambda xy:10.))
    lead=replace(ego,position=np.array([18.,0.]))
    adjacent=replace(ego,position=np.array([15.,4.]))
    rear=replace(ego,position=np.array([8.,0.]))
    e._check_objects=lambda:[lead,adjacent,rear]
    assert stop_approach_speed(e)==pytest.approx(.5)
    e._check_objects=lambda:[adjacent,rear]
    assert stop_approach_speed(e)==10.


def test_stop_boundary_rejection_identifies_reference_and_crossing_time():
    from autonav.contracts.planning import Maneuver
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.environment.womd_control.environment import scripted_proposal
    from tests.five_behavior.scenes import scene as five_scene
    e=FiveBehaviorEnvironment();e.reset(five_scene())
    e.set_stop_goal(np.array([8.,0.,0.]))
    receipt,b=e.select(Maneuver.STOP,e.token)
    assert receipt.accepted
    checked=e._check(Trajectory(scripted_proposal(e,b.token)),e._check_objects())
    assert not checked.valid and checked.reason=='COMMAND_VIOLATION'
    assert checked.first_failure['constraint']=='reference_stop_boundary'
    assert 0<checked.first_failure['time_from_now_s']<=3
    assert checked.first_failure['measured_value']>checked.first_failure['limit_value']
