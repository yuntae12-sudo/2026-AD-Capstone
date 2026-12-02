"""Selection checks without simulator stepping or learned-policy evaluation."""
import pytest

from src.scenarios.five_behavior_selection import (
    LoggedCandidateProbe, at_frame, describe_candidates, development_split,
)
from tests.five_behavior.scenes import scene


def test_frame_selection_preserves_source_tracks_map_and_signal_alignment():
    source = scene(signal=True)
    before = source.SerializeToString()
    selected = at_frame(source, 42)
    assert selected.current_time_index == 42
    selected.current_time_index = source.current_time_index
    assert selected.SerializeToString() == before
    assert source.SerializeToString() == before
    with pytest.raises(ValueError):
        at_frame(source, 150)
    source.tracks[0].states[41].valid = False
    with pytest.raises(ValueError, match='VALIDITY'):
        at_frame(source, 42)


def test_native_red_stop_disappears_when_logged_signal_turns_green():
    source = scene(signal=True,merge=False)
    red = describe_candidates(LoggedCandidateProbe().prepare(source, 2))
    assert red['STOP']['evidence']['classification'] == 'SIGNAL_RED'
    assert red['STOP']['eligible']
    green = describe_candidates(LoggedCandidateProbe().prepare(source, 42))
    # A native moving-obstacle stop is allowed but is not a queue label.
    assert 'STOP' not in green or not green['STOP']['eligible']


def test_moving_obstruction_is_not_a_stopped_traffic_queue():
    source = scene(merge=False)
    # Remove legal neighbors; unchanged production code may propose a STOP.
    for feature in source.map_features:
        if feature.HasField('lane'):
            feature.lane.ClearField('left_neighbors')
            feature.lane.ClearField('right_neighbors')
    moving = describe_candidates(LoggedCandidateProbe().prepare(source, 2))
    assert moving['STOP']['evidence']['classification'] == 'OTHER_OBSTRUCTION'
    assert not moving['STOP']['eligible']
    for state in source.tracks[1].states:
        state.velocity_x = 0
    stopped = describe_candidates(LoggedCandidateProbe().prepare(source, 2))
    assert stopped['STOP']['evidence']['classification'] == 'TRAFFIC_QUEUE'
    assert stopped['STOP']['eligible']


def test_probe_cannot_be_used_as_a_policy_environment():
    e = LoggedCandidateProbe().prepare(scene(), 2)
    with pytest.raises(RuntimeError, match='never execute'):
        e.step_waypoints(None,None)


def test_split_is_the_existing_scene_group_hash_not_frame_or_behavior():
    # Frozen IDs/buckets from the existing 2026-11-16 index; no scene data loaded.
    assert development_split('d96e67ea2a0669d3') == ('train', 23)
    assert development_split('8b4c1e7e09f5f4c3') == ('validation', 85)
    assert development_split('96d0ccbfef0829e5') == ('test', 93)
