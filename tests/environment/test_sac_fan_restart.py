"""Opt-in hybrid restart regressions; never a learned-policy success claim."""
import numpy as np
import pytest
from dataclasses import replace

from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.planning.trajectory import Trajectory
from autonav.contracts.planning import Source
from autonav.planning.sac.policy import proposal_from_action
from autonav.planning.fan.sac_fan_restart import LowSpeedFanReference
from tests.environment.test_womd_control import scene


def stopped(front_stationary=False):
    proto = scene()
    for state in proto.tracks[0].states:
        state.center_x=2.;state.velocity_x=0.;state.velocity_y=0.
    if front_stationary:
        for state in proto.tracks[1].states:
            state.center_x=8.;state.velocity_x=0.;state.velocity_y=0.
    return proto


@pytest.mark.parametrize("provider",["fixed_keep","fixed_follow"])
@pytest.mark.parametrize("guard",[False,True])
def test_negative_sac_endpoint_is_preserved_but_hybrid_reference_launches(provider,guard):
    e=SACPlanningEnvironment();e.reset(stopped(),provider_spec=provider)
    reference=LowSpeedFanReference(recover_reverse_paths=guard)
    original=proposal_from_action(e,e.token,np.tile([-.01,0.],(30,1)))
    assert original.xy_world[-1,0] < e.ego.position[0]
    initial_original=original
    raw_before=original.raw_u.copy();xy_before=original.xy_world.copy()
    for _ in range(15):
        ego=e.ego;proposal,info=reference.center(e,e.token,original)
        assert info["source"]=="LOW_SPEED_FORWARD_REFERENCE"
        np.testing.assert_array_equal(proposal.anchor_velocity_world,ego.velocity)
        np.testing.assert_array_equal(proposal.anchor_acceleration_world,ego.acceleration)
        assert np.all(proposal.xy_world[:,0]>=ego.position[0])
        check=e._check(Trajectory(proposal),e._check_objects())
        assert check.valid,check
        result,_=e.step_waypoints(proposal,e.token)
        assert result.source==Source.NEW and not result.terminated
        original=proposal_from_action(e,e.token,np.tile([-.01,0.],(30,1)))
    assert e.ego.speed>.5 and e.ego.position[0]>2.3
    np.testing.assert_array_equal(initial_original.raw_u,raw_before)
    np.testing.assert_array_equal(initial_original.xy_world,xy_before)
    assert xy_before[-1,0]<2.


@pytest.mark.parametrize("provider",["fixed_keep","fixed_follow"])
def test_moving_input_is_returned_unchanged(provider):
    e=SACPlanningEnvironment();e.reset(scene(),provider_spec=provider)
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    proposal,info=LowSpeedFanReference().center(e,e.token,original)
    assert proposal is original and info["source"]=="SAC_MEAN"


def test_close_stopped_follow_target_does_not_launch():
    e=SACPlanningEnvironment();e.reset(stopped(True),provider_spec="fixed_follow")
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    proposal,info=LowSpeedFanReference().center(e,e.token,original)
    assert info["desired_speed_mps"]==0.
    np.testing.assert_allclose(proposal.xy_world,np.tile(e.ego.position,(30,1)),atol=1e-12)
    result,_=e.step_waypoints(proposal,e.token)
    assert result.check_result.valid and e.ego.speed==0.


def test_forward_reference_keeps_full_collision_rejection():
    e=SACPlanningEnvironment();e.reset(stopped(True),provider_spec="fixed_keep")
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    proposal,_=LowSpeedFanReference().center(e,e.token,original)
    check=e._check(Trajectory(proposal),e._check_objects())
    assert not check.valid and check.reason=="PREDICTED_COLLISION"


def test_reset_does_not_carry_restart_mode_into_moving_episode():
    e=SACPlanningEnvironment();e.reset(stopped());reference=LowSpeedFanReference()
    reference.center(e,e.token,proposal_from_action(e,e.token,np.zeros((30,2))))
    assert reference.active
    e.reset(scene())
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    assert reference.center(e,e.token,original)[0] is original
    assert not reference.active


@pytest.mark.parametrize("override", [dict(enter_speed_mps=0), dict(exit_speed_mps=.01),
                                       dict(max_reference_jerk_mps3=21),
                                       dict(max_reference_acceleration_mps2=float("nan"))])
def test_rejects_invalid_reference_configuration(override):
    with pytest.raises(ValueError):
        LowSpeedFanReference(**override)


def test_missing_follow_target_never_substitutes_keep_reference():
    e=SACPlanningEnvironment();e.reset(stopped(),provider_spec="fixed_follow")
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    e.target_cache=None
    proposal,info=LowSpeedFanReference().center(e,e.token,original)
    assert proposal is original and info["error"]=="MISSING_FOLLOW_TARGET"


@pytest.mark.parametrize("speed", [1.495, .895, .295, 4.])
def test_reverse_guard_covers_moving_deceleration_not_only_rest(monkeypatch, speed):
    e=SACPlanningEnvironment();e.reset(scene())
    measured=replace(e.ego,velocity=np.array([speed,0.]),acceleration=np.array([-6.,0.]))
    monkeypatch.setattr(e,"planning_anchor",lambda token:measured)
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    saved=original.xy_world.copy()
    # This is the gap in v3: the mode was off while still moving after E-stop.
    assert LowSpeedFanReference().center(e,e.token,original)[0] is original
    proposal,info=LowSpeedFanReference(recover_reverse_paths=True).center(e,e.token,original)
    assert proposal is not original and info["activation_reason"]=="REVERSE_SAC_PATH"
    assert info["original_min_route_speed_mps"] < -.01
    assert np.min(proposal.xy_world[:,0]-measured.position[0]) >= -1e-9
    np.testing.assert_array_equal(proposal.anchor_velocity_world,measured.velocity)
    np.testing.assert_array_equal(proposal.anchor_acceleration_world,measured.acceleration)
    np.testing.assert_array_equal(original.xy_world,saved)
    # A replacement candidate is not automatically physically feasible. With
    # this saturated braking anchor it must not be claimed as an accepted plan.
    assert info["profile_status"]=="INFEASIBLE_FORWARD_COAST_CANDIDATE"
    trajectory=Trajectory(proposal)
    times=np.linspace(trajectory.start,trajectory.end,3001)
    assert np.min(trajectory.evaluate(times,1)[:,0]) >= -1e-6
    from autonav.safety.trajectory import _reference_kinematics
    from autonav.safety.types import CheckResult
    check=_reference_kinematics(trajectory,0)
    assert isinstance(check,CheckResult) and not check.valid
    assert "tangential_jerk" in check.violations
    assert check.first_failure["constraint"] in check.violations
    assert check.first_failure["measured_value"] > check.first_failure["limit_value"]


@pytest.mark.parametrize("provider",["fixed_keep","fixed_follow"])
def test_reverse_guard_keeps_forward_moving_proposal_unchanged(provider):
    e=SACPlanningEnvironment();e.reset(scene(),provider_spec=provider)
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    proposal,info=LowSpeedFanReference(recover_reverse_paths=True).center(e,e.token,original)
    assert proposal is original and info["source"]=="SAC_MEAN"
