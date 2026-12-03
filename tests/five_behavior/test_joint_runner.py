"""Runner/data/checkpoint unit tests; no real Waymax rollouts or policy training."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

from flax import struct
import numpy as np
import pytest

from autonav.contracts.planning import Maneuver, ObservationToken
from autonav.scenarios.five_behavior_selection import development_split
from autonav.training.sac.five_behavior import BalancedBehaviorReplay, BehaviorCollectionCounts
from autonav.training.sac.five_behavior_collection import collect_five_behavior_step
from autonav.scenarios.five_behavior_manifest import NativeScenes
from autonav.training.sac.five_behavior_data import MODES
from autonav.io import write_json
from autonav.training.sac.five_behavior_runner import checkpoint_run, restore, ready
from autonav.evaluation.sac.metrics import summarize_evaluation
from autonav.evaluation.sac.five_behavior import evaluation_supplier
from autonav.training.sac.replay import Transition
from tests.five_behavior.scenes import scene
from tests.five_behavior.test_logic import observation


def manifest_fixture(tmp_path):
    rows = []
    for split in ('train', 'validation'):
        proto = scene()
        proto.scenario_id = next(f'fixture-{i}' for i in range(1000)
                                 if development_split(f'fixture-{i}')[0] == split)
        raw = proto.SerializeToString()
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path/(digest+'.pb')).write_bytes(raw)
        for mode in MODES:
            if split == 'validation' and mode == 'MERGE':
                continue
            rows.append(dict(scene_id=proto.scenario_id, split=split, mode=mode,
                bucket=development_split(proto.scenario_id)[1], group_id=proto.scenario_id,
                cached_proto=digest+'.pb', raw_sha256=digest,
                original_current_time_index=proto.current_time_index, start_frame=2,
                remaining_ticks=len(proto.timestamps_seconds)-3, reset_verified=True,
                stop_goal_origin='native_map_or_current_objects_only',
                candidates={mode: dict(eligible=True, command={})}))
    (tmp_path/'report.json').write_text('{}\n')
    data = dict(schema_version='five_behavior_scene_manifest_v1', split_version='split_v2',
        report_sha256=hashlib.sha256((tmp_path/'report.json').read_bytes()).hexdigest(),
        status='INSUFFICIENT_MODE_COVERAGE', rows=rows)
    path = tmp_path/'manifest.json'
    write_json(path, data)
    return path, data


def test_native_manifest_preserves_frames_and_missing_validation(tmp_path):
    path, data = manifest_fixture(tmp_path)
    scenes = NativeScenes(path)
    assert scenes.coverage()['train']['MERGE']['unique_scenes'] == 1
    assert scenes.coverage()['validation']['MERGE']['unique_scenes'] == 0
    assert all(r['start_frame'] == 2 for r in scenes.rows)
    assert len(scenes.evaluation_rows(None)) == 4
    # Another start from one scene is a row, not a new independent scene.
    duplicate_start = dict(data['rows'][5], start_frame=3,
                           remaining_ticks=data['rows'][5]['remaining_ticks']-1)
    data['rows'].append(duplicate_start)
    write_json(path, data)
    scenes = NativeScenes(path)
    assert scenes.coverage()['validation']['KEEP']['rows'] == 2
    assert scenes.coverage()['validation']['KEEP']['unique_scenes'] == 1
    assert len(scenes.evaluation_rows(None)) == 4


@pytest.mark.parametrize('corruption,match', [('duplicate', 'duplicate'), ('sha', 'SHA'),
    ('split', 'split/hash'), ('native', 'native'), ('missing', 'missing native'),
    ('frame', 'start frame'), ('report', 'report checksum'), ('group', 'cross-split')])
def test_reject_bad_or_incomplete_manifest(tmp_path, corruption, match):
    path, data = manifest_fixture(tmp_path)
    if corruption == 'duplicate': data['rows'].append(data['rows'][0])
    elif corruption == 'sha': data['rows'][0]['raw_sha256'] = '0'*64
    elif corruption == 'split': data['rows'][0]['split'] = 'validation'
    elif corruption == 'native': data['rows'][0]['stop_goal_origin'] = 'injected'
    elif corruption == 'missing': data['rows'] = [r for r in data['rows'] if r['mode'] != 'MERGE']
    elif corruption == 'frame': data['rows'][0]['start_frame'] = 0
    elif corruption == 'report': data['report_sha256'] = '0'*64
    elif corruption == 'group': data['rows'][5]['group_id'] = data['rows'][0]['group_id']
    write_json(path, data)
    with pytest.raises(ValueError, match=match): NativeScenes(path)


def transition(mode, value=0., duration=1):
    o = observation(Maneuver(mode))
    return Transition(o, np.full((30, 2), value, np.float64), -.1, o,
                      duration, True, True, False, 'uid', 'scene', 0)


def test_schedule_recovers_rare_mode_and_readiness(tmp_path):
    path, _ = manifest_fixture(tmp_path)
    scenes = NativeScenes(path)
    counts = dict.fromkeys(MODES, 100)
    counts['KEEP'] = 0
    stored = dict.fromkeys(MODES, 100)
    stored['MERGE'] = 0
    rng = np.random.default_rng(4)
    assert scenes.choose(rng, counts, stored, 5)['mode'] == 'MERGE'
    replay = BalancedBehaviorReplay(20)
    for mode in MODES[:-1]: replay.add(transition(mode))
    assert not ready(replay, 4, 1)
    replay.add(transition('STOP'))
    assert ready(replay, 5, 1)


def test_reset_preserves_raw_timeline_and_rejects_rebound_goal(tmp_path):
    from autonav.contracts.planning import to_wire
    from autonav.scenarios.five_behavior_selection import LoggedCandidateProbe
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.scenarios.five_behavior_manifest import reset_selected
    path, _ = manifest_fixture(tmp_path)
    row = NativeScenes(path).for_mode('train', 'KEEP')[0]
    proto = parse_scenario(Path(row['proto_path']).read_bytes())
    draft = LoggedCandidateProbe().prepare(proto, 2).candidates()[Maneuver.KEEP][0]
    row['candidates']['KEEP']['command'] = to_wire(draft)
    captured = []
    boundary = NS(needs_ppo_action=True, token='reset',
                  ppo_observation=NS(action_mask=np.array([1, 0, 0, 0, 0], bool)))
    e = NS(reset=lambda p, seed: captured.append(p) or boundary,
           candidates=lambda: {Maneuver.KEEP: (draft, None, None)},
           select=lambda m, token: (NS(accepted=True), 'selected'))
    assert reset_selected(e, row, 0) == 'selected'
    assert captured[0].current_time_index == 2 and len(captured[0].timestamps_seconds) == 200
    assert proto.current_time_index == 0
    draft = replace(draft, desired_speed_mps=9.)
    with pytest.raises(ValueError, match='rebind'):
        reset_selected(e, row, 0)


def test_hybrid_hold_keeps_original_action_and_observes_each_tick(monkeypatch):
    import autonav.training.sac.five_behavior as collection
    token = ObservationToken('uid', 'scene', 0, 0)
    original = NS(raw_u=np.full((30, 2), .125, np.float64), observation_token=token)
    submitted = NS(raw_u=np.full((30, 2), 9., np.float64), observation_token=token)
    o = observation(Maneuver.STOP)
    boundary = NS(needs_sac_action=True, token=token, sac_observation=o)
    ego = NS(position=np.zeros(2))
    e = NS(token=token, ego=ego, frame=2, ego_at=lambda _: ego,
           route=NS(center=np.array([[0., 0.], [20., 0.]])))
    actual = []
    def advance(*args):
        pre = e.token
        e.token = replace(pre, sim_tick=pre.sim_tick+1)
        end = e.token.sim_tick == 3
        b = NS(needs_sac_action=end, needs_ppo_action=end, sac_observation=o, token=e.token)
        result = NS(pre_token=pre, post_tick=e.token.sim_tick, terminated=False,
                    truncated=False, sample_valid=True, next_boundary=b,
                    raw_proposal=submitted if pre.sim_tick == 0 else None)
        # collect_decision replaces StepResult, so use a tiny dataclass.
        from dataclasses import make_dataclass
        R = make_dataclass('Result', [(k, object) for k in vars(result)])
        return R(**vars(result)), b
    e.step_waypoints = e.step_forced = advance
    monkeypatch.setattr(collection, 'reward_for_tick', lambda *a: NS(training=1., sample_valid=True))
    selector = NS(select=lambda *a: (submitted, {'policy_action_changed': True}))
    def supplier(env, b):
        return NS(**(vars(b) | dict(sac_observation=observation(Maneuver.FOLLOW))))
    replay = BalancedBehaviorReplay(5)
    c = collect_five_behavior_step(e, boundary, lambda *a: original, selector, replay,
                                   supplier, lambda env, r, reward: actual.append(r.post_tick))
    assert actual == [1, 2, 3] and replay.size == 1
    assert c.step.result.raw_proposal is None and c.submitted_proposal is submitted
    np.testing.assert_array_equal(replay.arrays['raw_u'][0], original.raw_u)
    assert c.transition.delta_ticks == 3 and c.transition.discount == pytest.approx(.99**3)
    assert c.transition.reward == pytest.approx(1 + .99 + .99**2)
    assert c.transition.next_observation.features['command'][1] == 1


@struct.dataclass
class TinyState:
    updates: int = 0
    bc_updates: int = 0
    weight: float = 3.5
    actor: float = 1.0


def test_checkpoint_roundtrip_preserves_balanced_replay_and_all_rngs(tmp_path):
    replay = BalancedBehaviorReplay(10, seed=8)
    counts = BehaviorCollectionCounts()
    for i, mode in enumerate(MODES):
        t = transition(mode, i, i+1)
        replay.add(t); counts.record(t)
    rng = np.random.default_rng(12)
    policy = NS(rng=np.array([18, 22], np.uint32))
    progress = dict(episodes=5, valid_transitions=5, updates=0)
    path = checkpoint_run(tmp_path, TinyState(), replay, replay.versions, counts, policy, rng, progress, 'JOINT_TRAINING')
    state, restored, saved = restore(path, TinyState(), replay.versions, 'JOINT_TRAINING')
    assert isinstance(restored, BalancedBehaviorReplay) and state.weight == 3.5
    np.testing.assert_array_equal(replay.sample(25)['raw_u'], restored.sample(25)['raw_u'])
    clone_rng = np.random.default_rng(); clone_rng.bit_generator.state = saved['scene_rng']
    np.testing.assert_array_equal(rng.integers(1000, size=10), clone_rng.integers(1000, size=10))
    assert saved['policy_rng'] == [18, 22] and saved['actual_ticks']['STOP'] == 5
    with pytest.raises(ValueError, match='smoke'):
        restore(path, TinyState(), replay.versions, 'INTEGRATION_SMOKE_ONLY')
    (path/'learner.msgpack').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        restore(path, TinyState(), replay.versions, 'JOINT_TRAINING')


def test_missing_evaluation_is_null_not_failure_or_synthetic_success():
    coverage = {'validation': {m: {'unique_scenes': int(m != 'MERGE')} for m in MODES}}
    row = dict(initial_mode='STOP', scene_id='s', terminal_reason='RECORD_END',
        completed_commands={'STOP': 1}, stop_restarted_commands=0, stop_waiting_at_end=True,
        physical_ticks=40, policy_decisions=10)
    summary = summarize_evaluation([row], coverage)
    assert summary['MERGE']['status'] == 'NOT_EVALUATED'
    assert summary['MERGE']['collision_rate'] is None
    assert summary['STOP']['task_completion_rate'] == 1
    assert summary['STOP']['route_goal_rate'] == 0
    assert summary['STOP']['stop_restart_episodes'] == 0
    assert summary['STOP']['stop_waiting_episodes'] == 1
    row['invalid_ticks'] = 1
    invalid = summarize_evaluation([row], coverage)['STOP']
    assert invalid['status'] == 'DATA_ERRORS' and invalid['scorable_episodes'] == 0
    assert invalid['collision_rate'] is None


def test_small_stop_validation_includes_native_subtypes():
    scenes = NativeScenes.__new__(NativeScenes)
    scenes.rows = [dict(split='validation', mode='STOP', scene_id=str(i), start_frame=2,
                       candidates={'STOP': {'evidence': {'classification': kind}}})
                   for i, kind in enumerate(['TRAFFIC_QUEUE']*3 + ['STOP_SIGN', 'SIGNAL_RED'])]
    rows = scenes.evaluation_rows(3)
    assert len({r['scene_id'] for r in rows}) == 3
    assert {r['candidates']['STOP']['evidence']['classification'] for r in rows} == {
        'TRAFFIC_QUEUE', 'STOP_SIGN', 'SIGNAL_RED'}


def test_record_end_during_hold_remains_waiting_not_restart():
    from autonav.contracts.planning import Stage, Source, TerminalReason
    from autonav.evaluation.sac.metrics import EpisodeMetrics
    e = NS(route=NS(route_id='r', start_s=0., goal_s=50.),
           feedback=NS(stage=Stage.EXECUTING), settings={'stop_speed_tolerance_mps': .2})
    e.command = NS(command_id=4, draft=NS(maneuver=Maneuver.STOP))
    m = EpisodeMetrics({'start_frame': 2}, e, None)
    result = NS(executed_command_snapshot=e.command, source=Source.HOLD, event_flags=(),
                sample_valid=True, raw_proposal=None, terminated=False, truncated=True,
                terminal_reason=TerminalReason.RECORD_END)
    m.observe(e, result, NS(training=0.))
    assert m.stop_waiting_at_end and not m.stop_restarted


def test_evaluation_does_not_reissue_completed_lateral_command():
    chosen = []
    e = NS(select=lambda m, t: (chosen.append(m) or NS(accepted=True), 'next'))
    b = NS(token='token', ppo_observation=NS(action_mask=np.array([1, 1, 1, 1, 0], bool)))
    assert evaluation_supplier(Maneuver.MERGE)(e, b) == 'next'
    assert chosen == [Maneuver.FOLLOW]


def test_runner_loop_and_episode_resume_with_fake_physics_and_learner(tmp_path, monkeypatch):
    """Exercise orchestration, budget finishing, log/checkpoint and RNG restoration.

    Physics and optimization are doubles. This is not a training/Waymax result.
    """
    import autonav.training.sac.five_behavior_runner as runner
    path, _ = manifest_fixture(tmp_path)
    scenes = NativeScenes(path)
    config = dict(seed=0, minimum_replay_per_mode=1, warmup_transitions=5,
        replay_capacity=20, online_updates=2, batch_size=256, checkpoint_every_episodes=1,
        evaluation_every_updates=100, maximum_episodes=20, maximum_episodes_without_update=20,
        environment_configuration='unused', selector_configuration='configs/experiments/sac_fan_adaptive_v5.json')
    versions = dict(BalancedBehaviorReplay(1).versions, initialization={'kind':'fresh_actor_critics_optimizers_alpha_replay'})
    monkeypatch.setattr(runner, 'prepare', lambda *a: (config, scenes, versions,
        dict(coverage=scenes.coverage(), missing_validation_modes=['MERGE'])))
    monkeypatch.setattr(runner, 'initialize_joint', lambda *a, **kw: TinyState())
    monkeypatch.setattr(runner, 'make_policy', lambda *a: (NS(rng=np.array([0, 2], np.uint32), actor=1.), None))
    monkeypatch.setattr(runner, 'FiveBehaviorEnvironment', lambda *a: NS())
    def reset(e, row, seed):
        e.row, e.tick = row, 0
        e.token = NS(scene_id=row['scene_id'], episode_uid='test-episode')
        return NS(terminated=False, truncated=False)
    monkeypatch.setattr(runner, 'reset_selected', reset)
    class Metrics:
        def __init__(self, row, e, stream): self.ticks = Counter()
        def observe(self, *a): pass
        def decision(self, c): self.ticks['fake'] += 1
        def finish(self, e): return dict(terminal_reason='RECORD_END')
    from collections import Counter
    monkeypatch.setattr(runner, 'EpisodeMetrics', Metrics)
    def collect(e, b, proposer, selector, replay, command_supplier, tick_observer):
        e.tick += 1
        final = e.tick == 2
        t = replace(transition(e.row['mode']), bootstrap=not final, truncated=final)
        replay.add(t)
        return NS(transition=t, policy_proposal=NS(raw_u=t.raw_u),
                  step=NS(boundary=NS(terminated=False, truncated=final)))
    monkeypatch.setattr(runner, 'collect_five_behavior_step', collect)
    monkeypatch.setattr(runner, 'log_decision', lambda *a: None)
    def update(state, batch, size):
        assert size >= 5 and len(batch['reward']) == 256
        assert (batch['observation']['features']['command'][:, :5].sum(axis=0) >= 51).all()
        return state.replace(updates=state.updates+1, weight=state.weight+1), dict(state_finite=True)
    monkeypatch.setattr(runner, 'update', update)
    monkeypatch.setattr(runner, 'evaluate_state', lambda *a, **kw: None)
    out = tmp_path/'continuous'
    report = runner.train('unused', path, out)
    assert report['status'] == 'COMPLETE' and report['updates'] == 2
    assert report['episodes'] == 5 and report['valid_transitions'] == 10
    assert report['physical_ticks'] == 10 and set(report['collected_by_mode'].values()) == {2}
    partial = out/'checkpoints/episode-000003-update-0000000'
    resumed_out = tmp_path/'resumed'
    resumed_report = runner.train('unused', path, resumed_out, resume=partial)
    assert resumed_report['updates'] == 2 and resumed_report['episodes'] == 5
    full, full_replay, full_saved = restore(report['latest_checkpoint'], TinyState(), versions, 'JOINT_TRAINING')
    resumed, resumed_replay, resumed_saved = restore(resumed_report['latest_checkpoint'], TinyState(), versions, 'JOINT_TRAINING')
    assert full == resumed
    assert full_saved['counts'] == resumed_saved['counts']
    for key in full_replay.arrays:
        np.testing.assert_array_equal(full_replay.arrays[key][:10], resumed_replay.arrays[key][:10])
    np.testing.assert_array_equal(full_replay.sample(25)['raw_u'], resumed_replay.sample(25)['raw_u'])
    monkeypatch.setattr(runner, 'update_checked', lambda state, batch: update(state, batch, 9))
    smoke = runner.train('unused', path, tmp_path/'smoke', smoke=True)
    assert smoke['mode'] == 'INTEGRATION_SMOKE_ONLY' and smoke['updates'] == 1
    assert smoke['checkpoint_roundtrip_verified'] is True
