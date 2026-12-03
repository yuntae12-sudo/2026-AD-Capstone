"""STOP target selection regressions; completion/safety rules remain unchanged."""
import numpy as np
from dataclasses import replace
from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.environment.womd_control.geometry import project
from tests.five_behavior.scenes import scene


def fixture(front=15., enabled=True):
    p=scene(stopped=True,signal=True,merge=False)
    for s in p.tracks[1].states:
        s.center_x=front;s.velocity_x=0.
    e=FiveBehaviorEnvironment()
    e.settings['obstruction_binding']='current_obstruction_v3'
    if enabled:e.settings['stop_goal_binding']='nearest_relevant_v2'
    e.reset(p)
    e._neighbors=lambda mode: []  # isolate longitudinal candidate ordering
    e._candidate_cache=None
    return e


def test_nearest_queue_precedes_farther_red_line_without_servicing_signal():
    legacy=fixture(enabled=False);e=fixture()
    old=legacy.candidates()[Maneuver.STOP];new=e.candidates()[Maneuver.STOP]
    assert old[2]=='signal:1' and new[2]=='traffic'
    assert old[0].target_pose_world[0]==22.5
    assert new[0].target_pose_world[0]==8.
    _,b=e.select(Maneuver.STOP,e.token)
    assert e.stop_reasons=={'traffic'} and not e.stop_sign_served
    assert any(reason=='signal:1' for _,_,reason in e._map_stops())


def test_nearer_map_stop_stays_selected():
    e=fixture(front=40.)
    assert e.candidates()[Maneuver.STOP][2]=='signal:1'


def test_accepted_queue_target_is_not_moved_with_lead():
    e=fixture();e.select(Maneuver.STOP,e.token);goal=e.command.draft.target_pose_world.copy()
    t=e._state.sim_trajectory
    e._state=e._state.replace(sim_trajectory=t.replace(x=t.x.at[1,e.frame].add(6.)))
    e._candidate_cache=None
    np.testing.assert_array_equal(e.candidates()[Maneuver.STOP][0].target_pose_world,goal)
    assert e.stop_reasons=={'traffic'}


def test_stop_beyond_mission_is_not_offered_but_red_boundary_remains():
    e=fixture(front=40.)
    e.route=replace(e.route,goal_s=project(e.route.center,np.array([10.,0.]))[0])
    e._candidate_cache=None
    assert Maneuver.STOP not in e.candidates()
    assert any(reason=='signal:1' for _,_,reason in e._map_stops())


def test_current_signal_before_mission_remains_even_without_queue():
    e=fixture(front=80.)
    assert e.candidates()[Maneuver.STOP][2]=='signal:1'


def test_pending_candidates_do_not_depend_on_future_signal_or_track_states():
    e=fixture();before=e.candidates()[Maneuver.STOP][0].target_pose_world.copy()
    for f in e._scenario.dynamic_map_states[e.frame+1:]:f.lane_states[0].state=6
    for track in e._scenario.tracks:
        for s in track.states[e.frame+1:]:s.center_x+=10000;s.velocity_x=100.
    e._candidate_cache=None
    np.testing.assert_array_equal(e.candidates()[Maneuver.STOP][0].target_pose_world,before)
