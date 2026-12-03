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
