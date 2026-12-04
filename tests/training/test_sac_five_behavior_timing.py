import json
from pathlib import Path

import pytest

from scripts.web.observe_sac_five_behavior_timing import Intervals, Tail, publish_dashboard, summary


def decision(tick=1, uid='a', delta=1, inserted=True):
    return dict(episode_uid=uid, tick=tick, delta_ticks=delta, transition_inserted=inserted)


def test_collection_and_update_boundaries_include_hold_ticks_once():
    c = Intervals()
    c.event('decisions', decision(delta=3), 1)
    c.event('updates', dict(update=1, state_finite=True), 1.2)
    c.event('ticks', dict(episode_uid='a', tick=4), 1.8)
    c.event('decisions', decision(tick=4), 2)
    c.event('updates', dict(update=2, state_finite=True), 2.3)
    assert c.samples['collection'] == pytest.approx([.8])
    assert c.samples['learner'] == pytest.approx([.2, .3])
    assert c.samples['post_tick_bookkeeping'] == pytest.approx([.2])
    assert c.finite_updates == 2


@pytest.mark.parametrize('next_row', [decision(uid='b'), decision(tick=8)])
def test_episode_reset_and_missing_ticks_are_not_collection_time(next_row):
    c = Intervals()
    c.event('decisions', decision(), 1)
    c.event('updates', dict(update=1), 2)
    c.event('decisions', next_row, 100)
    assert c.samples['collection'] == []
    assert c.excluded['episode_or_tick_boundary'] == 1


def test_same_inotify_batch_cannot_produce_artificially_short_timings():
    c = Intervals()
    c.event('ticks', dict(episode_uid='a', tick=1), 1, group=4)
    c.event('decisions', decision(), 1.0001, group=4)
    c.event('updates', dict(update=1), 1.0002, group=4)
    c.event('decisions', decision(tick=2), 1.0003, group=4)
    assert all(not x for x in c.samples.values())
    assert c.excluded['same_notification_batch_learner'] == 1
    assert c.excluded['same_notification_batch_collection'] == 1
    assert c.excluded['same_notification_batch_post_tick'] == 1


def test_coalesced_logs_reset_pairs_and_ticks():
    c = Intervals()
    c.event('ticks', dict(episode_uid='a', tick=1), 1)
    c.event('decisions', decision(), 2)
    c.event('updates', dict(update=1), 3, ambiguous=True)
    c.event('decisions', decision(), 4)
    assert c.samples['learner'] == c.samples['collection'] == []
    assert len(c.samples['post_tick_bookkeeping']) == 1
    assert c.excluded['coalesced_updates'] == 1


def test_noninserted_decision_cannot_be_paired_with_learner():
    c = Intervals()
    c.event('decisions', decision(inserted=False), 1)
    c.event('updates', dict(update=1, state_finite=False, loss=float('nan')), 2)
    assert c.samples['learner'] == []
    assert c.finite_updates == 0


def test_tail_ignores_history_and_partial_start_but_waits_for_new_complete_line(tmp_path):
    path = tmp_path/'log.jsonl'
    path.write_bytes(b'{"old":1}\n{"partial":')
    tail = Tail(path)
    with path.open('ab') as stream:
        stream.write(b'1}\n{"new":2')
    assert tail.read() == []
    with path.open('ab') as stream:
        stream.write(b'}\n')
    assert tail.read() == [{'new': 2}]
    assert tail.read() == []


@pytest.mark.parametrize('replace', [False, True])
def test_tail_rejects_log_replacement_or_truncation(tmp_path, replace):
    path = tmp_path/'log.jsonl'
    path.write_text('{"old":1}\n')
    tail = Tail(path)
    if replace:
        new = tmp_path/'new'
        new.write_text('{"new":2}\n')
        new.replace(path)
    else:
        path.write_text('')
    with pytest.raises(ValueError, match='replaced or truncated'):
        tail.read()


def test_empty_measurement_is_unknown_and_outlier_is_preserved():
    assert summary([])['mean_ms'] is None
    measured = summary([.1]*19+[6])
    assert measured['median_ms'] == measured['p95_ms'] == 100
    assert measured['mean_ms'] > 300


def test_snapshot_run_binding_and_atomic_publication(tmp_path):
    run = tmp_path/'run'
    result = dict(run='run', stages={}, intervals=[1], resource_samples=[2], update_ids=[3])
    target = publish_dashboard(run, result)
    assert json.loads(target.read_text()) == dict(run='run', stages={})
    assert not list(target.parent.glob('*.tmp'))
    with pytest.raises(ValueError, match='mismatch'):
        publish_dashboard(tmp_path/'other', result)
