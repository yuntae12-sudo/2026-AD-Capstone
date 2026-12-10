from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope
from autonav.planning.references.longitudinal import pd_bounded_profile


def environment(speed,other_x,other_speed):
    ego=Ego(np.zeros(2),np.array([speed,0.]),np.zeros(2),True,0.,4.,2.)
    other=replace(ego,position=np.array([other_x,0.]),velocity=np.array([other_speed,0.]))
    return NS(ego=ego,target_route=NS(center=np.array([[-100.,0.],[100.,0.]])),_check_objects=lambda:[other])


def actual_pd_positions(ego,knots):
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=ego.position,anchor_velocity_world=ego.velocity,
        anchor_acceleration_world=ego.acceleration,anchor_yaw=0.,xy_world=np.c_[knots,np.zeros(30)]))
    memory=PDMemory();positions=[]
    for tick in range(30):
        control,memory=pd_control(tr,ego,memory,tick,longitudinal_kp=10.)
        ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
        positions.append(ego.position[0])
    return np.array(positions)


def test_moving_front_gap_is_not_a_static_wall_and_actual_pd_respects_time_bounds():
    e=environment(4.5,6.15,7.2)
    old=1.8  # Frozen obsolete static-wall bound for this recorded geometry.
    bounds=target_lane_progress_envelope(e,30.)
    assert old==pytest.approx(1.8)
    np.testing.assert_allclose(bounds.maximum,1.8+np.arange(1,31)*.72)
    assert pd_bounded_profile(4.5,0.,4.5,4.5,old,PDMemory(),16.,longitudinal_kp=10.) is None
    knots=pd_bounded_profile(4.5,0.,4.5,4.5,30.,PDMemory(),16.,longitudinal_kp=10.,
        minimum_positions=bounds.minimum,maximum_positions=bounds.maximum)
    assert knots is not None
    positions=actual_pd_positions(e.ego,knots)
    assert np.all(positions<=bounds.maximum+1e-7)
    assert positions[-1]>10.


def test_rear_crossing_current_ego_location_does_not_become_a_zero_progress_wall():
    e=environment(5.,-14.,8.)
    bounds=target_lane_progress_envelope(e,30.)
    assert bounds.front_count==0 and bounds.rear_count==1
    np.testing.assert_array_equal(bounds.maximum,np.full(30,30.))
    assert bounds.minimum[-1]==pytest.approx(14.35)
    knots=pd_bounded_profile(5.,0.,5.,5.,30.,PDMemory(),16.,longitudinal_kp=10.,
        minimum_positions=bounds.minimum,maximum_positions=bounds.maximum)
    assert knots is not None
    assert np.all(actual_pd_positions(e.ego,knots)>=bounds.minimum-1e-7)


def test_contradictory_front_rear_envelope_fails_instead_of_clipping_away_overlap():
    e=environment(2.,5.,0.)
    rear=replace(e.ego,position=np.array([-5.,0.]),velocity=np.array([8.,0.]))
    front=e._check_objects()[0];e._check_objects=lambda:[front,rear]
    bounds=target_lane_progress_envelope(e,30.)
    assert np.any(bounds.minimum>bounds.maximum)
    assert pd_bounded_profile(2.,0.,2.,2.,30.,PDMemory(),16.,minimum_positions=bounds.minimum,
        maximum_positions=bounds.maximum) is None
    witness=bounds.conflict_witness()
    assert witness['reason']=='LONGITUDINAL_BOUNDS_CONFLICT'
    assert witness['time_from_now_s']==pytest.approx(.2)
    assert witness['minimum_progress_m']==pytest.approx(.95)
    assert witness['maximum_progress_m']==pytest.approx(.65)
    assert witness['deficit_m']==pytest.approx(.3)


def test_rear_bound_can_conflict_with_finite_map_without_a_front_vehicle():
    bounds=target_lane_progress_envelope(environment(4.,-20.,12.),19.)
    assert bounds.front_count==0 and bounds.rear_count==1
    witness=bounds.conflict_witness()
    assert witness['time_from_now_s']==pytest.approx(2.9)
    assert witness['minimum_progress_m']==pytest.approx(19.15)
    assert witness['maximum_progress_m']==19.
    assert target_lane_progress_envelope(environment(4.,-20.,12.),30.).conflict_witness() is None


@pytest.mark.parametrize('upper',[np.ones(29),np.r_[np.ones(29),np.nan]])
def test_invalid_upper_envelopes_are_rejected(upper):
    with pytest.raises(ValueError,match='maximum_positions'):
        pd_bounded_profile(1.,0.,1.,1.,30.,PDMemory(),16.,maximum_positions=upper)
