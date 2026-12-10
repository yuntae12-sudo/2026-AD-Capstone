from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import Source
from autonav.environment.five_behavior.avoid_completion import completion_space, obstruction_cleared
from tests.five_behavior.test_obstruction_binding import context


def setup_clearance():
    e,objects=context()
    # Ego in the destination lane; obstruction remains ahead in the source lane.
    objects[7]=replace(e.ego,position=np.array([40.,4.]),velocity=np.array([2.,0.]))
    e.feedback=NS(source=Source.NEW)
    e._prediction_objects=lambda selected:list(selected.values())
    return e,objects


def test_evasion_does_not_require_passing_and_preserves_progress_space():
    e,objects=setup_clearance()
    assert objects[7].position[0]>e.ego.position[0]
    assert obstruction_cleared(e,e.route,7)
    assert completion_space(e.route,e.ego,2.)
    assert not completion_space(e.route,replace(e.ego,position=np.array([97.,0.])),2.)


@pytest.mark.parametrize('y,vy',[(1.,0.),(4.,-2.),(3.2,0.)])
def test_current_overlap_margin_and_future_cut_in_do_not_complete(y,vy):
    e,objects=setup_clearance()
    objects[7]=replace(objects[7],position=np.array([40.,y]),velocity=np.array([2.,vy]))
    assert not obstruction_cleared(e,e.route,7)


@pytest.mark.parametrize('source',[Source.BRAKE,Source.EMERGENCY,Source.HOLD])
def test_fallback_stop_does_not_count_as_evasion(source):
    e,_=setup_clearance();e.feedback.source=source
    assert not obstruction_cleared(e,e.route,7)


def test_missing_obstruction_is_not_success():
    e,objects=setup_clearance();objects.clear()
    assert not obstruction_cleared(e,e.route,7)


@pytest.mark.parametrize('semantics,completes',[('safe_evasion_v2',True),('passed_target_v1',False)])
def test_completion_requires_continuous_dwell_and_preserves_legacy(semantics,completes):
    from autonav.contracts.planning import ExecutionFeedback, Stage, Maneuver, CommandDraft
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    # State-machine unit fixture, not a physical rollout or WOMD evidence.
    e,objects=setup_clearance()
    e.target_route=e.route;e.command_start_s=0.;e.command_start_tick=0
    e.tick=1;e.dwell=0;e.terminated=False;e.truncated=False;e.terminal_reason=None
    e.completed_keys=set();e._actual_events=()
    e.settings.update(avoid_completion=semantics,maneuver_timeout_ticks=120,
        completion_heading_deg=10.,merge_completion_progress_m=2.,completion_dwell_ticks=10)
    e.feedback=ExecutionFeedback(None,1,True,Stage.COMMITTED,True,True,Source.NEW,None,False,None,False)
    # Use the production command schema, while keeping physics out of this unit test.
    from autonav.contracts.planning import Direction
    draft=CommandDraft(maneuver=Maneuver.AVOID,route_id='r',source_lane_id=1,
        target_lane_id=2,target_agent_id=7,direction=Direction.LEFT,
        desired_speed_mps=10.,allowed_corridor_id='r:corridor',target_pose_world=None,
        time_gap_s=1.5,minimum_gap_m=3.,preferred_front_id=None,preferred_rear_id=None,
        binding_policy_version='five_behavior_v1')
    executed=NS(draft=draft)
    installed=[];e._install=lambda draft,route:installed.append(draft)
    for _ in range(9):FiveBehaviorEnvironment._after_physics(e,executed)
    assert not installed
    e.feedback=replace(e.feedback,source=Source.EMERGENCY)
    FiveBehaviorEnvironment._after_physics(e,executed)
    if semantics=='safe_evasion_v2':assert e.dwell==0
    e.feedback=replace(e.feedback,source=Source.NEW)
    for _ in range(10):FiveBehaviorEnvironment._after_physics(e,executed)
    assert bool(installed)==completes
    if completes:assert installed[0].maneuver==Maneuver.KEEP and e.completion_event
