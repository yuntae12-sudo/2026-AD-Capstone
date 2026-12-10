"""Causal traffic diagnostic tests; synthetic scenes are not WOMD evidence."""
import json
from pathlib import Path
import numpy as np
import pytest
import jax.numpy as jnp
from waymax import datatypes
from autonav.environment.five_behavior.reactive_rear import BoundedRearIDM, validate_trial
from autonav.scenarios.womd20 import scenario_to_waymax
from tests.five_behavior.scenes import scene


def state_fixture():
    p=scene(merge=False)
    for tick in range(200):
        ego=p.tracks[0].states[tick]
        ego.center_x=0.;ego.velocity_x=0.
        rear=p.tracks[1].states[tick]
        rear.center_x=-15.+tick;rear.velocity_x=10.
    state,_=scenario_to_waymax(p)
    return datatypes.update_state_by_log(state,3)


def test_rear_brakes_for_ego_and_ego_hidden_control_is_local():
    state=state_fixture()
    visible=BoundedRearIDM(22,10.,True)
    hidden=BoundedRearIDM(22,10.,False)
    a,valid=visible.update_speed(state);b,_=hidden.update_speed(state)
    assert float(a[1]) < float(b[1])
    assert float(a[1]) == pytest.approx(9.8,abs=1e-5)
    assert bool(valid[1])
    np.testing.assert_array_equal(visible.is_controlled_func(state),[False,True,False,False])
    assert bool(state.current_sim_trajectory.valid[0,0])  # ego not erased in simulator


def test_speed_uses_current_traffic_not_logged_future_velocities():
    state=state_fixture();policy=BoundedRearIDM(22,10.)
    original=policy.update_speed(state)[0]
    changed=state.replace(log_trajectory=state.log_trajectory.replace(
        vel_x=state.log_trajectory.vel_x.at[:,3:].set(999.),
        vel_y=state.log_trajectory.vel_y.at[:,3:].set(-999.)))
    np.testing.assert_allclose(original,policy.update_speed(changed)[0])


def test_emergency_closing_gap_keeps_hard_deceleration_and_no_reverse():
    state=state_fixture();t=state.sim_trajectory
    t=t.replace(x=t.x.at[1,2].set(-4.01),vel_x=t.vel_x.at[1,1].set(10.6))
    state=state.replace(sim_trajectory=t)
    speeds,_=BoundedRearIDM(22,10.).update_speed(state)
    assert float(speeds[1]) >= 9.4-1e-5
    assert float(speeds[1]) <= 10.


def test_waymax_wiring_changes_only_selected_rear_and_preserves_past():
    from waymax import config,dynamics,env
    runtime=env.PlanningAgentEnvironment(
        dynamics.InvertibleBicycleModel(dt=.1,max_accel=6.,max_steering=.3,normalize_actions=False),
        config.EnvironmentConfig(max_num_objects=4,init_steps=3,controlled_object=config.ObjectType.SDC),
        sim_agent_actors=[BoundedRearIDM(22,10.)],sim_agent_params=[None])
    before=runtime.reset(state_fixture())
    after=runtime.step(before,datatypes.Action(data=jnp.zeros(2,dtype=jnp.float32),valid=jnp.array([True])))
    assert int(after.timestep)==int(before.timestep)+1
    assert float(after.current_sim_trajectory.speed[1,0]) < 10.
    for field in ('x','y','vel_x','vel_y','yaw','valid'):
        np.testing.assert_array_equal(getattr(before.sim_trajectory,field)[:,:3],getattr(after.sim_trajectory,field)[:,:3])
        np.testing.assert_array_equal(getattr(after.sim_trajectory,field)[2:,3],getattr(after.log_trajectory,field)[2:,3])


def test_route_end_invalidates_selected_rear_without_sentinel_ghost_or_reentry():
    from waymax import config, dynamics
    from autonav.environment.five_behavior.reactive_rear import ReactiveRearEnvironment
    state = state_fixture()
    # The moving rear reaches its own logged geometry end on the next step.
    log = state.log_trajectory
    state = state.replace(log_trajectory=log.replace(
        valid=log.valid.at[1, 3:].set(False)))
    runtime = ReactiveRearEnvironment(
        dynamics.InvertibleBicycleModel(dt=.1, max_accel=6., max_steering=.3,
                                       normalize_actions=False),
        config.EnvironmentConfig(max_num_objects=4, init_steps=3,
                                 controlled_object=config.ObjectType.SDC),
        sim_agent_actors=[BoundedRearIDM(22, 10.)], sim_agent_params=[None])
    before = runtime.reset(state)
    action = datatypes.Action(data=jnp.zeros(2, dtype=jnp.float32),
                              valid=jnp.array([True]))
    after = runtime.step(before, action)
    assert not bool(after.current_sim_trajectory.valid[1, 0])
    assert not bool(runtime.step(after, action).current_sim_trajectory.valid[1, 0])
    for field in ('x', 'y', 'vel_x', 'vel_y', 'yaw', 'valid'):
        np.testing.assert_array_equal(getattr(before.sim_trajectory, field)[:, :3],
                                      getattr(after.sim_trajectory, field)[:, :3])
        np.testing.assert_array_equal(getattr(after.sim_trajectory, field)[2:, 3],
                                      getattr(after.log_trajectory, field)[2:, 3])


def test_reactive_training_cannot_be_enabled_by_omitting_guard(tmp_path):
    from autonav.training.sac.configuration import load_configuration
    source=Path('configs/training/sac.json')
    c=json.loads(source.read_text())
    environment=json.loads(Path('configs/environment/five_behavior_base.json').read_text())
    environment['experimental_traffic']=dict(status='COMPARISON_ONLY_NOT_ADOPTED',
        model='bounded_rear_idm_v1',ego_visible=True)
    environment_path=tmp_path/'environment.json';environment_path.write_text(json.dumps(environment))
    c['environment_configuration']=str(environment_path)
    p=tmp_path/'configuration.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='diagnostic only'):load_configuration(p)


@pytest.mark.parametrize('value',[None,'false',0,1])
def test_visibility_must_be_explicit_boolean(value):
    with pytest.raises(ValueError):validate_trial(dict(status='COMPARISON_ONLY_NOT_ADOPTED',model='bounded_rear_idm_v1',ego_visible=value))
