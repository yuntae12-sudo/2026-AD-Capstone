from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from autonav.environment.five_behavior.mapped_rear import MappedRearIDM
from autonav.environment.five_behavior.reactive_rear import BoundedRearIDM
from tests.five_behavior.test_reactive_rear import state_fixture
import pytest


def case():
    state=state_fixture();t=state.sim_trajectory;f=int(state.timestep)
    t=t.replace(x=t.x.at[0,f].set(20.),valid=t.valid.at[2:,f].set(False))
    log=state.log_trajectory
    log=log.replace(x=log.x.at[1].set(jnp.linspace(-15.,-5.,log.shape[-1])))
    state=state.replace(sim_trajectory=t,log_trajectory=log)
    path=np.array([[-50.,0.],[100.,0.]])
    return state,MappedRearIDM(22,10.,path,SimpleNamespace(center=path))


def test_current_lead_is_seen_beyond_the_logged_route_end():
    state,actor=case()
    old=BoundedRearIDM(22,10.).update_speed(state)[0]
    new=actor.update_trajectory(state)
    assert float(old[1])>=9.99
    assert float(new.vel_x[1,0])<float(old[1])
    assert 9.4-1e-5<=float(new.vel_x[1,0])<=10.
    f=int(state.timestep);t=state.sim_trajectory
    hidden=state.replace(sim_trajectory=t.replace(valid=t.valid.at[0,f].set(False)))
    assert float(actor.update_trajectory(hidden).vel_x[1,0])>float(new.vel_x[1,0])


def test_other_lane_does_not_become_lead_and_future_velocities_are_unused():
    state,actor=case();t=state.sim_trajectory;f=int(state.timestep)
    adjacent=state.replace(sim_trajectory=t.replace(y=t.y.at[0,f].set(10.)))
    assert float(actor.update_trajectory(adjacent).vel_x[1,0])>=9.99
    changed=state.replace(log_trajectory=state.log_trajectory.replace(
        vel_x=jnp.full_like(state.log_trajectory.vel_x,999.)))
    np.testing.assert_array_equal(actor.update_trajectory(state).vel_x,actor.update_trajectory(changed).vel_x)


def test_jitted_update_keeps_unselected_objects_and_is_finite():
    state,actor=case();update=jax.jit(actor.update_trajectory)(state)
    for name in ('x','y','vel_x','vel_y','yaw','valid'):
        actual=np.asarray(getattr(update,name));expected=np.asarray(getattr(state.current_sim_trajectory,name))
        np.testing.assert_array_equal(actual[[0,2,3]],expected[[0,2,3]])
        assert np.isfinite(actual).all()


def test_recorded_path_is_retained_when_map_cannot_support_extension():
    from autonav.environment.five_behavior.mapped_rear import continued_path
    for log_end,reason in ((30.,'LOG_REACHES_KNOWN_MAP_END'),
                           (10.,'EXTENSION_REJECTED_FOOTPRINT_OUTSIDE_CORRIDOR')):
        scenario=SimpleNamespace(tracks=[SimpleNamespace(id=22,states=[
            SimpleNamespace(center_x=x,center_y=0.,valid=True) for x in (-10.,log_end)])])
        current=SimpleNamespace(position=np.array([0.,0.]),length=4.,width=2.)
        route=SimpleNamespace(center=np.array([[0.,0.],[20.,0.]]),length=20.,
                              lane_ids=(1,),contains=lambda *args:False)
        path,info=continued_path(scenario,22,current,route)
        np.testing.assert_array_equal(path,[[0.,0.],[log_end,0.]])
        assert info['extension_length_m']==0 and info['extension_status']==reason


def static_case():
    states=[SimpleNamespace(center_x=0.,center_y=0.,velocity_x=0.,velocity_y=0.,valid=True)
            for _ in range(3)]
    return (SimpleNamespace(tracks=[SimpleNamespace(id=22,states=states)]),
            SimpleNamespace(position=np.zeros(2),speed=0.),
            SimpleNamespace(lane_ids=(1,)))


def test_stationary_geometry_retains_log_but_moving_or_missing_data_still_fails():
    from autonav.environment.five_behavior.mapped_rear import continued_path
    scenario,current,route=static_case()
    path,info=continued_path(scenario,22,current,route)
    assert path is None and info['geometry']=='stationary_log_retained_v1'
    scenario.tracks[0].states[1].velocity_x=1.
    with pytest.raises(ValueError,match='GEOMETRY_TOO_SHORT'):
        continued_path(scenario,22,current,route)
    scenario.tracks[0].states=scenario.tracks[0].states[:1]
    with pytest.raises(ValueError,match='GEOMETRY_TOO_SHORT'):
        continued_path(scenario,22,current,route)


def test_static_attachment_keeps_runtime_and_actor_instead_of_removing_it(monkeypatch):
    from autonav.environment.five_behavior import reactive_rear as rear
    from autonav.contracts.planning import Maneuver
    scenario,current,route=static_case()
    state=state_fixture();runtime=object();step=object()
    e=SimpleNamespace(settings={'experimental_traffic':dict(model='mapped_command_rear_idm_v3',
        status='USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT',ego_visible=True)},
        traffic_experiment={'selected_actor_id':None},_state=state,_scenario=scenario,
        _objects=lambda:{22:current},route=route,tick=2,_runtime=runtime,_step=step,
        command=SimpleNamespace(draft=SimpleNamespace(maneuver=Maneuver.FOLLOW)))
    monkeypatch.setattr(rear,'select_rear',lambda e:(22,route))
    monkeypatch.setattr(rear,'_initialized_overlap',lambda t:np.zeros(4,bool))
    rear.maybe_attach(e)
    assert e._runtime is runtime and e._step is step and e._state is state
    assert e.traffic_experiment['selected_actor_id']==22
    assert e.traffic_experiment['state']=='STATIONARY_LOG_RETAINED'
    assert e.traffic_experiment['actor_validity_semantics']=='original_log_validity'
    rear.maybe_attach(e)  # Already handled: no repeated actor or runtime changes.
    assert e._state is state


def test_lane_rear_scope_requires_separate_mapped_comparison():
    from autonav.environment.five_behavior.reactive_rear import validate_trial
    trial=dict(status='COMPARISON_ONLY_NOT_ADOPTED',model='mapped_command_rear_idm_v3',
               ego_visible=True,selection_scope='retain_rears_per_command_lane')
    validate_trial(trial)
    for change in ({'status':'USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT'},
                   {'model':'bounded_rear_idm_v1'},{'ego_visible':False},
                   {'selection_scope':'all_actors'}):
        with pytest.raises(ValueError):validate_trial(dict(trial,**change))


def test_new_lane_adds_one_actor_preserves_history_and_never_replaces_first(monkeypatch):
    from autonav.environment.five_behavior import reactive_rear as rear, mapped_rear
    from autonav.contracts.planning import Maneuver
    from waymax import datatypes
    from waymax.env.planning_agent_environment import PlanningAgentSimulatorState
    state=PlanningAgentSimulatorState(**state_fixture());first=SimpleNamespace(lane_ids=(1,),center=np.array([[-50.,0.],[200.,0.]]))
    second=SimpleNamespace(lane_ids=(2,),center=np.array([[-50.,4.],[200.,4.]]))
    current={22:SimpleNamespace(speed=10.),33:SimpleNamespace(speed=4.)}
    e=SimpleNamespace(settings={'experimental_traffic':dict(model='mapped_command_rear_idm_v3',
        status='COMPARISON_ONLY_NOT_ADOPTED',ego_visible=True,selection_scope='retain_rears_per_command_lane')},
        _state=state,_scenario=None,_objects=lambda:current,route=first,target_route=second,
        tick=2,start_frame=2,command=SimpleNamespace(draft=SimpleNamespace(maneuver=Maneuver.FOLLOW)))
    rear.attach(e,0)
    monkeypatch.setattr(rear,'select_rear',lambda e:(22 if e._reactive_route is first else 33,e._reactive_route))
    monkeypatch.setattr(rear,'_initialized_overlap',lambda t:np.zeros(4,bool))
    monkeypatch.setattr(mapped_rear,'continued_path',lambda scenario,oid,current,route:(route.center,{'test':True}))
    rear.maybe_attach(e);original=e._runtime._sim_agent_actors[0]
    e.command.draft.maneuver=Maneuver.AVOID
    rear.maybe_attach(e)
    assert e.traffic_experiment['selected_actor_ids']==[22,33]
    assert e._runtime._sim_agent_actors[0] is original
    for old,new in zip(jax.tree_util.tree_leaves(state.sim_trajectory),jax.tree_util.tree_leaves(e._state.sim_trajectory)):
        np.testing.assert_array_equal(old,new)
    runtime=e._runtime
    rear.maybe_attach(e)
    e.command.draft.maneuver=Maneuver.FOLLOW
    rear.maybe_attach(e)
    assert e._runtime is runtime and len(runtime._sim_agent_actors)==2
    action=datatypes.Action(data=jnp.zeros(2,dtype=jnp.float32),valid=jnp.array([True]))
    after=e._step(e._state,action)
    assert float(after.current_sim_trajectory.speed[1,0])<10.
    for field in ('x','y','vel_x','vel_y','yaw','valid'):
        np.testing.assert_array_equal(getattr(after.sim_trajectory,field)[:,:3],getattr(state.sim_trajectory,field)[:,:3])
        np.testing.assert_array_equal(getattr(after.sim_trajectory,field)[3,3],getattr(state.log_trajectory,field)[3,3])


def test_route_end_invalidation_applies_to_every_controlled_actor():
    from waymax import config,dynamics,datatypes
    from autonav.environment.five_behavior.reactive_rear import ReactiveRearEnvironment
    state=state_fixture();log=state.log_trajectory
    state=state.replace(log_trajectory=log.replace(valid=log.valid.at[1:3,3:].set(False)))
    runtime=ReactiveRearEnvironment(dynamics.InvertibleBicycleModel(dt=.1,max_accel=6.,max_steering=.3,normalize_actions=False),
        config.EnvironmentConfig(max_num_objects=4,init_steps=3,controlled_object=config.ObjectType.SDC),
        sim_agent_actors=[BoundedRearIDM(22,10.),BoundedRearIDM(33,4.)],sim_agent_params=[None,None])
    before=runtime.reset(state)
    action=datatypes.Action(data=jnp.zeros(2,dtype=jnp.float32),valid=jnp.array([True]))
    after=jax.jit(runtime.step)(before,action)
    assert not np.asarray(after.current_sim_trajectory.valid[1:3,0]).any()
    assert not np.asarray(runtime.step(after,action).current_sim_trajectory.valid[1:3,0]).any()
    assert bool(after.current_sim_trajectory.valid[3,0])


@pytest.mark.parametrize('prior,desired',[(2.641917,0.),(-6.5,30.)])
@pytest.mark.parametrize('mapped',[False,True])
def test_jerk_uses_actual_prior_acceleration_when_log_is_outside_hard_bounds(prior,desired,mapped):
    state=state_fixture();f=int(state.timestep);t=state.sim_trajectory
    t=t.replace(vel_x=t.vel_x.at[1,f-1].set(10.-.1*prior))
    if prior<0:t=t.replace(valid=t.valid.at[0,f].set(False))
    state=state.replace(sim_trajectory=t)
    if mapped:
        path=np.array([[-50.,0.],[200.,0.]])
        actor=MappedRearIDM(22,desired,path,SimpleNamespace(center=path))
        speed=float(np.hypot(actor.update_trajectory(state).vel_x[1,0],actor.update_trajectory(state).vel_y[1,0]))
    else:speed=float(BoundedRearIDM(22,desired).update_speed(state)[0][1])
    actual_prior=(10.-float(t.speed[1,f-1]))/.1
    actual=(speed-10.)/.1
    assert -6.-1e-3<=actual<=2.+1e-3
    assert abs(actual-actual_prior)/.1<=20.+1e-3


@pytest.mark.parametrize('kind',['mapped','bounded'])
def test_stopping_releases_braking_before_zero_speed_breaks_jerk(kind,monkeypatch):
    """Pilot rear5: 2.140606m/s, sustained brake demand, fixed ±20m/s³."""
    state,actor=case();f=int(state.timestep)
    if kind=='bounded':
        actor=BoundedRearIDM(22,10.)
        monkeypatch.setattr(actor,'_get_accel',lambda *args:jnp.full((4,),-100.))
    v=2.140606;old_a=0.
    for _ in range(12):
        t=state.sim_trajectory
        rear_x=float(t.x[1,f])
        t=t.replace(x=t.x.at[0,f].set(rear_x+4.01),
            vel_x=t.vel_x.at[1,f].set(v).at[1,f-1].set(v-.1*old_a),
            vel_y=t.vel_y.at[1,f].set(0.).at[1,f-1].set(0.))
        state=state.replace(sim_trajectory=t)
        speed=(float(actor.update_speed(state)[0][1]) if kind=='bounded'
               else float(actor.update_trajectory(state).vel_x[1,0]))
        a=(speed-v)/.1
        assert -6.001<=a<=2.001
        assert abs((a-old_a)/.1)<=20.001
        assert speed>=0.
        v,old_a=speed,a
    assert v<1e-5 and abs(old_a)<1e-4


def test_stop_feasibility_does_not_hide_impossible_recorded_history():
    from autonav.environment.five_behavior.rear_physics import bounded_rear_speed
    speed,feasible=bounded_rear_speed(jnp.array(.340606),jnp.array(-6.),jnp.array(-100.))
    assert not bool(feasible)
    assert float(speed)==0.
    # The old infeasible state still violates jerk: do not silently rewrite history.
    assert abs((float(speed)-.340606)/.1+6.)/.1>20.


def test_feasible_speed_filter_survives_varying_demands_and_jit():
    from autonav.environment.five_behavior.rear_physics import bounded_rear_speed
    step=jax.jit(bounded_rear_speed)
    rng=np.random.default_rng(11)
    speeds=jnp.array([0.,.01,.3,2.14,10.,30.],dtype=jnp.float32)
    acceleration=jnp.zeros_like(speeds)
    for _ in range(150):
        desired=jnp.asarray(rng.uniform(-50.,5.,6),dtype=jnp.float32)
        following,feasible=step(speeds,acceleration,desired)
        assert np.asarray(feasible).all()
        new_a=(following-speeds)/.1
        assert np.asarray(following>=0.).all()
        assert np.asarray((new_a>=-6.001)&(new_a<=2.001)).all()
        assert np.max(np.abs(np.asarray((new_a-acceleration)/.1)))<=20.001
        speeds,acceleration=following,new_a
