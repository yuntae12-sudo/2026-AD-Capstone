from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.control import Ego
from autonav.scenarios.road_geometry import Route
from autonav.environment.five_behavior.obstruction import obstruction_candidates, avoid_has_completion_space, moving_follow_target
from autonav.contracts.planning import Maneuver


def context():
    center=np.array([[0.,0.],[100.,0.]])
    route=Route('r',(1,),center,center+[0,2],center-[0,2],np.array([[0,2],[100,2],[100,-2],[0,-2]]),np.array([15.,15.]),0.,90.,())
    ego=Ego(np.array([10.,0.]),np.array([10.,0.]),np.zeros(2),True,0.,4.,2.)
    objects={}
    e=NS(ego=ego,route=route,_objects=lambda:objects,
         command=NS(draft=NS(desired_speed_mps=10.)),settings=dict(prediction_horizon_s=3.,prediction_step_s=.1,stop_speed_tolerance_mps=.2))
    e.episode_uid='stop-fixture';e.command.command_id=1;e.stop_reasons={'traffic'}
    e._map_stops=lambda:[];e._check_objects=lambda:list(objects.values())
    return e,objects


def test_faster_front_car_is_not_a_slow_obstruction_but_crossing_remains():
    e,objects=context()
    objects[1]=replace(e.ego,position=np.array([40.,0.]),velocity=np.array([12.,0.]))
    assert obstruction_candidates(e)==[]
    objects[2]=replace(e.ego,position=np.array([30.,4.]),velocity=np.array([0.,-2.]))
    assert obstruction_candidates(e)==[2]


def test_stationary_obstacle_and_slow_lead_are_still_candidates():
    e,objects=context()
    objects[1]=replace(e.ego,position=np.array([40.,0.]),velocity=np.array([7.,0.]))
    assert obstruction_candidates(e)==[1]
    objects[1]=replace(objects[1],velocity=np.zeros(2))
    assert obstruction_candidates(e)==[1]


def test_follow_target_is_not_a_fixed_traffic_stop_while_moving():
    e,objects=context();objects[1]=replace(e.ego,velocity=np.array([7.,0.]))
    choices={Maneuver.FOLLOW:(NS(target_agent_id=1),None,None)}
    assert moving_follow_target(e,1,choices)
    objects[1]=replace(objects[1],velocity=np.zeros(2))
    assert not moving_follow_target(e,1,choices)


def test_partial_cutout_remains_lead_only_in_occupancy_trial():
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    e,objects=context()
    objects[1]=replace(e.ego,position=np.array([25.,1.8]),velocity=np.array([7.,0.]))
    objects[2]=replace(e.ego,position=np.array([45.,0.]),velocity=np.zeros(2))
    e._scenario=NS(tracks=[NS(id=oid,object_type=1) for oid in objects])
    assert not e.route.contains(objects[1].position,0.,4.,2.)
    assert FiveBehaviorEnvironment._lead(e)==2
    e.settings['experimental_lead_binding']={'status':'COMPARISON_ONLY_NOT_ADOPTED','model':'lane_occupancy_v1'}
    assert FiveBehaviorEnvironment._lead(e)==1
    # Once fully outside the lane, or crossing it sideways, it is not a lead.
    objects[1]=replace(objects[1],position=np.array([25.,4.]))
    assert FiveBehaviorEnvironment._lead(e)==2
    objects[1]=replace(objects[1],position=np.array([25.,1.8]),yaw=np.pi/2)
    assert FiveBehaviorEnvironment._lead(e)==2


def test_finite_map_pass_space_is_required_without_extrapolation():
    e,_=context()
    assert not avoid_has_completion_space(e.route,e.ego,replace(e.ego,position=np.array([105.,0.])))
    assert avoid_has_completion_space(e.route,e.ego,replace(e.ego,position=np.array([40.,0.])))


def test_stop_objective_reacts_to_fixed_goal_before_profile_runs_out_of_space():
    from autonav.planning.references.command_reference import CommandReference
    e,_=context();e.command.draft.maneuver=Maneuver.STOP
    e.command.draft.target_pose_world=np.array([11.,0.,0.])
    e.settings.update(stop_comfort_decel_mps2=2.,stop_position_tolerance_m=1.)
    r=CommandReference(None)
    assert r.desired_speed(e,.7,10.)<1.1
    e.ego=replace(e.ego,position=np.array([10.5,0.]))
    assert r.desired_speed(e,.2,10.)==0.


def test_stop_arrival_conditions_residual_without_falsifying_measured_anchor():
    from autonav.planning.references.longitudinal import pd_profile
    from autonav.planning.references.command_reference import CommandReference
    from autonav.planning.trajectory import Trajectory
    # Recorded failure geometry, translated to local coordinates: nonzero
    # measured lateral acceleration must not be replaced with a fake zero.
    ego=Ego(np.zeros(2),np.array([-.04167633,-1.46248186]),
            np.array([.04179895,1.25255108]),True,-1.59515393,5.286,2.332)
    e,_=context();e.ego=ego;e.command.draft.maneuver=Maneuver.STOP;e.command.draft.target_pose_world=np.array([10.,0.,0.])
    f=ego.velocity/ego.speed;n=np.array([-f[1],f[0]])
    d=pd_profile(ego.speed,float(ego.acceleration@f),0.,1.26799882,1.76207524)
    ref=CommandReference(None);points,speeds=ref.make_points(e,d)
    residual=np.outer(np.sin(np.arange(1,31)*.2)*.0004,n)
    points+=ref.residual_offset(e,speeds,residual,f,n)
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
                    anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,xy_world=points))
    np.testing.assert_allclose(tr.evaluate(0.,1),ego.velocity,atol=1e-10)
    np.testing.assert_allclose(tr.evaluate(0.,2),ego.acceleration,atol=1e-10)
    t=np.linspace(0.,3.,30001);v,a,j=(tr.evaluate(t,d) for d in (1,2,3));speed=np.linalg.norm(v,axis=1)
    cross=lambda x,y:x[:,0]*y[:,1]-x[:,1]*y[:,0]
    rate=cross(v,j)/np.maximum(speed,1e-9)**3-3*cross(v,a)*np.sum(v*a,axis=1)/np.maximum(speed,1e-9)**5
    assert abs(rate[speed>=.01]).max()<.5
