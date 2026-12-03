"""Regression checks on the production interpolant, not relaxed tolerances."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.contracts.control import Ego
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import _reference_kinematics
from autonav.planning.references.sac_pd_reference import pd_profile
from autonav.planning.references.sac_pd_reference_v6 import StopArrivalReference
from autonav.planning.references.sac_pd_reference_v7 import HorizonResidualReference


def trajectory(points,velocity,acceleration,yaw=0.):
    return Trajectory(NS(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=yaw,
        anchor_velocity_world=np.array(velocity),anchor_acceleration_world=np.array(acceleration),
        xy_world=np.array(points)))


def test_braking_suffix_is_not_snapped_into_an_artificial_jerk_spike():
    # The recorded signal STOP failure used this feasible bounded profile.
    # Its last points fit inside 1mm while braking derivatives remain nonzero.
    d=pd_profile(5.669044991968335,-.93399048,0.,5.3493792964335585,22.5744027586784,jerk_budget=16.)
    tr=trajectory(np.c_[d,np.zeros(30)],[5.669044991968335,0.],[-.93399048,0.])
    assert tr.edited_indices==()
    np.testing.assert_allclose(tr.evaluate(np.arange(1,31)*.1)[:,0],d,atol=1e-12)
    assert isinstance(_reference_kinematics(tr,0),tuple)


def test_numerical_rest_still_aligns_without_changing_measured_anchor():
    tr=trajectory(np.full((30,2),1e-7),[0.,0.],[0.,0.])
    assert tr.edited_indices and tr.max_edit_m<.001
    np.testing.assert_array_equal(tr.evaluate([0.,.1,3.]),np.zeros((3,2)))


def test_uniform_residual_gain_avoids_braking_gain_derivative_violation():
    data=json.loads((Path(__file__).parents[1]/'fixtures/stop_residual_curvature.json').read_text())
    ego=Ego(np.zeros(2),np.array(data['velocity']),np.array(data['acceleration']),True,data['yaw'],5.286,2.332)
    e=NS(ego=ego,command=NS(draft=NS(maneuver=Maneuver.STOP)))
    forward=ego.velocity/ego.speed;normal=np.array([-forward[1],forward[0]])
    points=np.array(data['points']);speeds=np.array(data['speeds']);residual=np.array(data['residual'])
    curves=[points+ref.residual_offset(e,speeds,residual,forward,normal)
            for ref in (StopArrivalReference(None),HorizonResidualReference(None))]
    old,new=[_reference_kinematics(trajectory(p,ego.velocity,ego.acceleration,ego.yaw),0) for p in curves]
    assert not old.valid and 'curvature_rate' in old.violations
    assert isinstance(new,tuple)
    tr=trajectory(curves[1],ego.velocity,ego.acceleration,ego.yaw)
    np.testing.assert_allclose(tr.evaluate(0.,1),ego.velocity,atol=1e-12)
    np.testing.assert_allclose(tr.evaluate(0.,2),ego.acceleration,atol=1e-12)


def test_stop_objective_approaches_goal_without_relaxing_tolerance():
    from autonav.planning.references.sac_pd_reference_v8 import StopApproachReference
    from tests.five_behavior.test_obstruction_binding import context
    from dataclasses import replace
    e,_=context();e.ego=replace(e.ego,velocity=np.array([.585,0.]))
    e._check_objects=lambda:[]
    e.command.draft.maneuver=Maneuver.STOP
    e.command.draft.target_pose_world=np.array([12.374,0.,0.])
    e.settings.update(stop_position_tolerance_m=1.,stop_comfort_decel_mps2=2.)
    ref=StopApproachReference(None)
    assert .585<ref.desired_speed(e,1.88,.376)<np.sqrt(2*.8*1.88)
    e.command.draft.target_pose_world=np.array([10.59,0.,0.])
    assert ref.desired_speed(e,.29,.1)==0.
    assert e.settings['stop_position_tolerance_m']==1.


def test_slow_keep_can_reach_mapped_goal_but_fast_and_stop_reserves_stay():
    from dataclasses import replace
    from tests.five_behavior.test_obstruction_binding import context
    from autonav.planning.references.sac_pd_reference_v9 import EarlyStopReference
    from autonav.planning.references.sac_pd_reference_v10 import MapEndRestartReference
    e,_=context();e._check_objects=lambda:[]
    e.ego=replace(e.ego,position=np.array([97.,0.]),velocity=np.zeros(2))
    e.route=replace(e.route,goal_s=97.8)
    e.command.draft.maneuver=Maneuver.KEEP
    old,new=EarlyStopReference(None),MapEndRestartReference(None)
    assert e.route.length-e.ego.length/2-old.map_end_reserve(e)<e.route.goal_s
    assert e.route.length-e.ego.length/2-new.map_end_reserve(e)>e.route.goal_s
    assert new.desired_speed(e,.85,0.)==.5
    e.route=replace(e.route,goal_s=np.float64(97.8))
    assert isinstance(new.near_end_restart(e),bool)
    e.ego=replace(e.ego,velocity=np.array([2.,0.]))
    assert new.map_end_reserve(e)==old.map_end_reserve(e)
    e.ego=replace(e.ego,velocity=np.zeros(2));e.command.draft.maneuver=Maneuver.STOP
    assert new.map_end_reserve(e)==old.map_end_reserve(e)


def test_distance_bound_includes_actual_pd_travel_not_only_reference_points():
    from autonav.contracts.control import PDMemory
    from autonav.control.pd import pd_control
    from autonav.control.vehicle_model import advance
    from autonav.planning.references.sac_pd_reference import pd_reference_speed
    from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile, pd_response_matrices
    memory=PDMemory();speed=.1;limit=.3
    first=pd_reference_speed(speed,.4,memory)
    old=pd_profile(speed,0.,.5,first,limit,jerk_budget=16.)
    new=pd_bounded_profile(speed,0.,.5,first,limit,memory,16.)
    assert new is not None and old.max()<=limit+1e-9
    actual=[]
    for knots in [old,new]:
        ego=Ego(np.zeros(2),np.array([speed,0.]),np.zeros(2),True,0.,4.,2.)
        tr=trajectory(np.c_[knots,np.zeros(30)],ego.velocity,ego.acceleration)
        state=memory;positions=[]
        assert isinstance(_reference_kinematics(tr,0),tuple)
        for tick in range(30):
            control,state=pd_control(tr,ego,state,tick)
            ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
            positions.append(ego.position[0])
        actual.append(positions)
    assert max(actual[0])>limit+.004
    assert max(actual[1])<=limit+1e-5
    expected=pd_response_matrices(speed,memory)[0]@np.r_[1.,new]
    # Numerical-rest alignment can change the tail; the actual PD rollout
    # above must still respect the bound. Before alignment the affine response
    # must agree with the production controller without a fitted tolerance.
    prefix=max(1,min(tr.edited_indices,default=31)-2)
    np.testing.assert_allclose(actual[1][:prefix],expected[:prefix],atol=1e-10)


def test_approaching_stop_bounds_pd_with_existing_braking_memory():
    from autonav.contracts.control import PDMemory
    from autonav.control.pd import pd_control
    from autonav.control.vehicle_model import advance
    from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
    # STOP 82b9 tick28 scalar anchor/memory, with the same common PD gains.
    speed=5.27357435550213;acceleration=-.9379547281666913;limit=8.049977519340825
    memory=PDMemory(previous_e_v=-.15630016285553072,filtered_de_v=-.001526344127188771,
                    last_a=-.9379536115459032,errors_valid=True,applied_control_valid=True)
    args=(speed,acceleration,2.6916500083418615,4.953870699468068,limit)
    old=pd_profile(*args,jerk_budget=16.)
    new=pd_bounded_profile(*args,memory,16.)
    travelled=[]
    for knots in [old,new]:
        assert knots is not None
        ego=Ego(np.zeros(2),np.array([speed,0.]),np.array([acceleration,0.]),True,0.,5.286,2.332)
        tr=trajectory(np.c_[knots,np.zeros(30)],ego.velocity,ego.acceleration)
        assert isinstance(_reference_kinematics(tr,0),tuple)
        state=memory
        for tick in range(30):
            control,state=pd_control(tr,ego,state,tick)
            ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
        travelled.append(ego.position[0])
    assert travelled[0]>limit+.3
    assert travelled[1]<=limit+1e-5


def test_stop_goal_settles_without_accelerating_out_of_dwell_or_leaking_commands():
    from dataclasses import replace
    from tests.five_behavior.test_obstruction_binding import context
    from autonav.planning.references.sac_pd_reference_v14 import StopSettlingReference
    e,_=context();e._check_objects=lambda:[];e.episode_uid='stop-test';e.command.command_id=2
    e.command.draft.maneuver=Maneuver.STOP;e.command.draft.target_pose_world=np.array([10.99,0.,0.])
    e.settings.update(stop_position_tolerance_m=1.,stop_speed_tolerance_mps=.2,stop_comfort_decel_mps2=2.)
    e.ego=replace(e.ego,velocity=np.array([.09,0.]))
    ref=StopSettlingReference(None)
    assert ref.desired_speed(e,.69,.3)==0.
    # Preserve the STOP objective even if controller transients raise speed.
    e.ego=replace(e.ego,velocity=np.array([.25,0.]))
    assert ref.desired_speed(e,.69,.3)==0.
    e.command.command_id=3
    assert ref.desired_speed(e,.69,.3)>0.
    e.ego=replace(e.ego,velocity=np.array([.09,0.]));assert ref.desired_speed(e,.69,.3)==0.
    e.command.draft.target_pose_world=np.array([12.,0.,0.])
    assert ref.desired_speed(e,1.7,.3)>0.
    assert e.settings['stop_position_tolerance_m']==1. and e.settings['stop_speed_tolerance_mps']==.2
