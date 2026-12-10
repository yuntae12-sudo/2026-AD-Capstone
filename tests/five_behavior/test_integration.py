"""Explicit user-run real Waymax integration on synthetic controlled fixtures."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('JAX_ENABLE_X64','true')
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver, Direction, Stage, Source, ContractError
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.environment.womd_control.environment import scripted_proposal
from autonav.training.sac.five_behavior import collect_decision, BalancedBehaviorReplay
from tests.five_behavior.scenes import scene, reference_proposal


@pytest.mark.parametrize('mode',list(Maneuver))
def test_each_mode_executes_and_stores_actual_transition(mode):
    e=FiveBehaviorEnvironment();b=e.reset(scene())
    if mode==Maneuver.STOP:
        b=e.set_stop_goal(np.array([20.,0.,0.]))
    receipt,b=e.select(mode,e.token)
    assert receipt.accepted and e.command.draft.maneuver==mode
    r=BalancedBehaviorReplay(4,versions={'semantics':'five-v1'})
    c=collect_decision(e,b,reference_proposal,r)
    assert c.result.executed_command_snapshot.draft.maneuver==mode
    assert c.result.source==Source.NEW, c.result.check_result
    if mode in (Maneuver.MERGE,Maneuver.AVOID):
        proposal=c.result.raw_proposal
        left=np.array([-np.sin(proposal.anchor_yaw),np.cos(proposal.anchor_yaw)])
        offset=float((proposal.xy_world[-1]-proposal.anchor_world_xy)@left)
        sign=1 if e.command.draft.direction==Direction.LEFT else -1
        assert sign*offset>.1, 'lateral verification must actually propose a lane change'
    assert e.tick==1 and r.size==1 and np.isfinite(c.reward.training)
    np.testing.assert_array_equal(r.arrays['raw_u'][0],c.result.raw_proposal.raw_u)
    assert c.transition.next_observation.features['command'].shape==(19,)
    assert c.transition.bootstrap == (not (c.result.terminated or c.result.truncated))


def test_stop_hold_release_does_not_end_route_episode():
    e=FiveBehaviorEnvironment();e.reset(scene(stopped=True))
    e.set_stop_goal(np.r_[e.ego.position,0.],reasons=('external',),resume=Maneuver.KEEP)
    _,b=e.select(Maneuver.STOP,e.token)
    for _ in range(e.settings['completion_dwell_ticks']):
        result,b=e.step_waypoints(scripted_proposal(e,e.token),e.token)
    assert e.feedback.stage==Stage.HOLD and not b.needs_sac_action
    assert not b.terminated
    with pytest.raises(ContractError):e.select(Maneuver.KEEP,e.token)
    e.clear_stop_reason('external')
    result,b=e.step_forced(e.token)
    assert e.command.draft.maneuver==Maneuver.KEEP and b.needs_sac_action
    assert result.raw_proposal is None and not b.terminated


@pytest.mark.parametrize('enabled,front_x,reasons,releases', [
    (False,20.,('traffic',),False),
    (True,20.,('traffic',),True),
    (True,6.,('traffic',),False),
    (True,20.,('traffic','external'),False),
])
def test_traffic_stop_release_trial_checks_current_space_and_other_causes(enabled,front_x,reasons,releases):
    p=scene(stopped=True)
    for state in p.tracks[1].states:
        state.center_x=front_x
        state.velocity_x=0.
    e=FiveBehaviorEnvironment()
    if enabled:
        e.settings['experimental_stop_release']={
            'status':'COMPARISON_ONLY_NOT_ADOPTED','model':'current_front_clearance_v1'}
    e.reset(p)
    e.set_stop_goal(np.r_[e.ego.position,0.],reasons=reasons,resume=Maneuver.KEEP)
    e.select(Maneuver.STOP,e.token)
    for _ in range(e.settings['completion_dwell_ticks']):
        e.step_waypoints(scripted_proposal(e,e.token),e.token)
    assert (e.command.draft.maneuver==Maneuver.KEEP)==releases
    if not releases:
        assert e.feedback.stage==Stage.HOLD


@pytest.mark.parametrize('front_x,releases',[(7.5,False),(8.,False),(8.2,True)])
def test_stationary_queue_release_requires_progress_outside_completed_stop_band(front_x,releases):
    p=scene(stopped=True)
    for state in p.tracks[1].states:
        state.center_x=front_x;state.velocity_x=0.
    e=FiveBehaviorEnvironment()
    e.settings['experimental_stop_release']={
        'status':'COMPARISON_ONLY_NOT_ADOPTED','model':'available_progress_v2'}
    e.reset(p)
    e.set_stop_goal(np.r_[e.ego.position,0.],reasons=('traffic',),resume=Maneuver.KEEP)
    e.select(Maneuver.STOP,e.token)
    for _ in range(e.settings['completion_dwell_ticks']):
        e.step_waypoints(scripted_proposal(e,e.token),e.token)
    assert (e.command.draft.maneuver==Maneuver.KEEP)==releases
    if not releases:assert e.feedback.stage==Stage.HOLD


def test_signal_hold_accumulates_actual_ticks_and_restarts_without_fake_actions():
    p=scene(stopped=True,signal=True)
    for state in p.dynamic_map_states:
        state.lane_states[0].stop_point.x=2.5
    e=FiveBehaviorEnvironment();e.reset(p)
    _,b=e.select(Maneuver.STOP,e.token)
    for _ in range(e.settings['completion_dwell_ticks']-1):
        _,b=e.step_waypoints(scripted_proposal(e,e.token),e.token)
    r=BalancedBehaviorReplay(4)
    c=collect_decision(e,b,scripted_proposal,r)
    assert c.transition.delta_ticks>1 and r.size==1
    assert c.result.source==Source.HOLD and c.result.raw_proposal is None
    assert c.boundary.needs_sac_action and not c.result.terminated
    assert e.command.draft.maneuver==Maneuver.FOLLOW
    assert c.transition.observation.features['command'][4]==1
    assert c.transition.next_observation.features['command'][1]==1
    assert c.transition.discount==pytest.approx(.99**c.transition.delta_ticks)
    start=e.ego.position.copy()
    result,b=e.step_waypoints(reference_proposal(e,e.token),e.token)
    assert result.source==Source.NEW, result.check_result
    assert e.ego.position[0]>start[0], 'resume command must produce actual forward motion'


@pytest.mark.parametrize('mode',[Maneuver.MERGE,Maneuver.AVOID])
def test_lateral_target_is_locked_immediately_after_acceptance(mode):
    e=FiveBehaviorEnvironment();e.reset(scene())
    _,b=e.select(mode,e.token)
    assert e.feedback.stage==Stage.COMMITTED and not b.needs_ppo_action
    with pytest.raises(ContractError):e.select(Maneuver.KEEP,e.token)
    target=e.command.draft.target_lane_id
    _,b=e.step_waypoints(scripted_proposal(e,e.token),e.token)
    assert e.command.draft.target_lane_id==target


def test_both_sides_blocked_offer_stop_and_only_safe_side_is_selected():
    p=scene()
    for track in (p.tracks[2],p.tracks[3]):
        for tick,state in enumerate(track.states):state.center_x=4*tick*.1
    e=FiveBehaviorEnvironment();e.reset(p)
    assert Maneuver.AVOID not in e.candidates() and Maneuver.STOP in e.candidates()
    # Removing only the right blocker must select RIGHT, despite the left tie rule.
    for state in p.tracks[3].states:state.center_x+=110
    e.reset(p)
    assert e.candidates()[Maneuver.AVOID][0].direction.value=='RIGHT'


def test_command_switch_updates_next_observation_before_replay_close():
    e=FiveBehaviorEnvironment();b=e.reset(scene())
    for _ in range(4): _,b=e.step_waypoints(scripted_proposal(e,e.token),e.token)
    old=e.command.command_id
    def switch(env,boundary):return env.select(Maneuver.FOLLOW,boundary.token)[1]
    c=collect_decision(e,b,scripted_proposal,command_supplier=switch)
    assert e.command.command_id>old
    assert c.transition.observation.features['command'][0]==1
    assert c.transition.next_observation.features['command'][1]==1
    assert c.result.executed_command_snapshot.draft.maneuver==Maneuver.KEEP


def test_parallel_lane_is_not_misreported_as_merge():
    e=FiveBehaviorEnvironment();e.reset(scene(merge=False))
    assert Maneuver.MERGE not in e.candidates()
    assert Maneuver.AVOID in e.candidates()


def test_signals_are_observed_and_future_states_not_read():
    p=scene(signal=True)
    e=FiveBehaviorEnvironment();b=e.reset(p)
    assert b.sac_observation.item_masks['signals'].any()
    assert Maneuver.STOP in e.candidates()
    before=e._boundary().sac_observation.flatten().copy()
    for state in e._scenario.dynamic_map_states[e.frame+1:]:
        for light in state.lane_states: light.state=3
    np.testing.assert_array_equal(before,e._boundary().sac_observation.flatten())


def test_wrong_candidate_and_old_waypoint_are_rejected():
    e=FiveBehaviorEnvironment();b=e.reset(scene())
    old=scripted_proposal(e,b.token)
    _,b=e.select(Maneuver.FOLLOW,b.token)
    with pytest.raises(ContractError):e.step_waypoints(old,b.token)
    bad=replace(e.command.draft,target_agent_id=999999)
    from autonav.contracts.planning import CommandRequest, ExecutionRequest
    request=CommandRequest('bad','bad',bad,ExecutionRequest.EXECUTE,'test')
    receipt,_=e.submit_behavior(request,e.token)
    assert not receipt.accepted


def test_rear_obstruction_does_not_create_stop_at_moving_ego(monkeypatch, tmp_path):
    configuration=json.loads(Path('configs/environment/five_behavior_base.json').read_text())
    configuration['obstruction_binding']='current_obstruction_v3'
    path=tmp_path/'environment.json';path.write_text(json.dumps(configuration))
    e=FiveBehaviorEnvironment(path)
    e.reset(scene())
    # Isolate traffic fallback with no eligible adjacent lane. Keep the object
    # available to obstruction prediction and safety checking in both cases.
    other=replace(e.ego,position=e.ego.position+np.array([-11.6,0.]),
                  velocity=e.ego.velocity+np.array([3.,0.]))
    monkeypatch.setattr(e,'_objects',lambda:{999:other})
    monkeypatch.setattr(e,'_avoid_target',lambda:999)
    monkeypatch.setattr(e,'_neighbors',lambda mode:[])
    e._candidate_cache=None
    assert Maneuver.STOP not in e.candidates()
    other=replace(other,position=e.ego.position+np.array([15.,0.]),velocity=np.zeros(2))
    e._candidate_cache=None
    assert e.candidates()[Maneuver.STOP][2]=='traffic'
    # Explicit/signal stop goals must survive even with only a rear obstruction.
    other=replace(other,position=e.ego.position+np.array([-11.6,0.]))
    e.set_stop_goal(np.r_[e.ego.position+np.array([20.,0.]),e.ego.yaw],reasons=('external',))
    assert Maneuver.STOP in e.candidates()
