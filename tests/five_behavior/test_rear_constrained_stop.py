from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v27 import rear_clearance_positions
from autonav.planning.references.sac_pd_reference_v28 import traffic_stop_distance
from autonav.planning.references.sac_pd_reference_v30 import virtual_stop_excess


def test_clearance_profile_is_met_by_unchanged_pd_and_impossible_bound_fails():
    memory=PDMemory();lower=np.arange(1,31)*.1-.1
    points=pd_bounded_profile(1.,0.,1.,1.,4.,memory,16.,longitudinal_kp=10.,minimum_positions=lower)
    assert points is not None
    e=Ego(np.zeros(2),np.array([1.,0.]),np.zeros(2),True,0.,4.,2.)
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=e.position,anchor_velocity_world=e.velocity,
        anchor_acceleration_world=e.acceleration,anchor_yaw=0.,xy_world=np.c_[points,np.zeros(30)]))
    for tick in range(30):
        control,memory=pd_control(tr,e,memory,tick,longitudinal_kp=10.)
        e=advance(e,control.acceleration_mps2,control.curvature_per_m)
        assert e.position[0]>=lower[tick]-1e-7
        assert e.position[0]<=4.+1e-7
    assert pd_bounded_profile(1.,0.,1.,1.,1.,PDMemory(),16.,minimum_positions=np.ones(30)*2.) is None


def test_rear_constraint_uses_existing_deceleration_and_excludes_adjacent_lane():
    e=Ego(np.zeros(2),np.array([1.,0.]),np.zeros(2),True,0.,4.,2.)
    other=replace(e,position=np.array([-8.,0.]),velocity=np.array([4.,0.]))
    cv=rear_clearance_positions(e,[other]);braking=rear_clearance_positions(e,[replace(other,prediction_deceleration_mps2=1.)])
    assert cv[-1]==pytest.approx(8.305)
    assert braking[-1]==pytest.approx(3.805)
    assert np.all(braking<=cv)
    assert not rear_clearance_positions(e,[replace(other,position=np.array([-8.,4.]))]).any()
    assert not rear_clearance_positions(e,[replace(other,position=np.array([8.,0.]))]).any()


def test_passing_nominal_stop_center_does_not_grant_fresh_travel_budget():
    e=NS(route=NS(center=np.array([[0.,0.],[20.,0.]])),
         ego=NS(position=np.array([10.7,0.])),
         command=NS(draft=NS(target_pose_world=np.array([10.,0.,0.]))))
    assert traffic_stop_distance(e,.85)==pytest.approx(.15)
    e.ego.position[0]=10.9
    assert traffic_stop_distance(e,.85)==0.


def test_virtual_stop_refinement_measures_actual_pd_footprint_overshoot():
    ego=Ego(np.zeros(2),np.array([1.,0.]),np.zeros(2),True,0.,4.,2.)
    route=NS(center=np.array([[0.,0.],[20.,0.]]),project_many=lambda p:(p[:,0],p,np.tile([1.,0.],(len(p),1))))
    e=NS(ego=ego,memory=PDMemory(),route=route,tick=0,longitudinal_kp=10.,
         settings={'stop_position_tolerance_m':1.},command=NS(draft=NS(target_pose_world=[1.,0.,0.])))
    proposal=NS(generated_tick=0,anchor_world_xy=ego.position,anchor_velocity_world=ego.velocity,
        anchor_acceleration_world=ego.acceleration,anchor_yaw=0.,xy_world=np.c_[np.arange(1,31)*.1,np.zeros(30)])
    assert virtual_stop_excess(e,proposal)==pytest.approx(1.)
    e.command.draft.target_pose_world=[10.,0.,0.]
    assert virtual_stop_excess(e,proposal)==0.
