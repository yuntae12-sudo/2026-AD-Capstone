#!/usr/bin/env python3
"""Bounded real collection/checkpoint audit, with no optimizer updates.

Diagnostic configurations may be inspected here but are never promoted to
training. A successful storage audit is not a driving-performance gate.
"""
from autonav.paths import repository_root
import argparse
import os
from pathlib import Path
import sys

ROOT = repository_root()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conditions', nargs='+', required=True,
                        help='Exactly one TRAIN scene_id:start_frame:MODE per mode.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a fresh diagnostic output directory')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_ENABLE_X64'] = 'true'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import hashlib
    import json
    import time
    import numpy as np
    from flax import serialization
    import jax
    from autonav.contracts.planning import Maneuver
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.planning.fan.configuration import command_selector
    from autonav.training.sac.five_behavior import BalancedBehaviorReplay
    from autonav.training.sac.five_behavior_collection import collect_five_behavior_step
    from autonav.io import read_json, write_json
    from autonav.scenarios.five_behavior_manifest import reset_selected
    from autonav.scenarios.five_behavior_manifest import MODES
    from autonav.training.sac.preflight import prepare
    from autonav.planning.sac.inference import make_policy
    from autonav.evaluation.sac.five_behavior import evaluation_supplier
    from autonav.evaluation.sac.metrics import EpisodeMetrics
    from autonav.training.sac.five_behavior_initialization import initialize_joint
    from autonav.planning.sac.observation import pack_observation
    from autonav.training.sac.checkpoint import save_checkpoint, load_checkpoint

    config, scenes, versions, preflight = prepare(args.configuration, args.manifest)
    pool = {f"{r['scene_id']}:{r['start_frame']}:{r['mode']}": r
            for r in scenes.rows if r['split'] == 'train'}
    if (len(args.conditions) != 5 or len(set(args.conditions)) != 5
            or any(key not in pool for key in args.conditions)
            or {pool[key]['mode'] for key in args.conditions} != set(MODES)):
        parser.error('requires exactly five distinct TRAIN conditions covering all modes')
    rows = [pool[key] for key in args.conditions]
    if any(r['remaining_ticks'] > 200 for r in rows):
        parser.error('bounded audit requires episodes of at most 200 remaining ticks')
    out = args.output.resolve()
    out.mkdir(parents=True)
    state = initialize_joint(config)
    digest = lambda value: hashlib.sha256(serialization.to_bytes(value)).hexdigest()
    before = digest(state)
    replay = BalancedBehaviorReplay(capacity=1000, seed=config['seed'], versions=versions)
    report = dict(scope='FIVE_BEHAVIOR_COLLECTION_AUDIT', status='RUNNING',
                  traffic_semantics=versions.get('traffic_semantics',{'model':'log_replay'}),
                  integration_passed=False, training_ready=False, training_updates=0,
                  replay_use='DIAGNOSTIC_ONLY_NOT_TRAINING_INITIALIZATION',
                  selected_conditions=args.conditions, versions=versions, preflight=preflight,
                  episodes=[], physical_ticks=0, transitions=0, hold_transitions=0,
                  state_sha256_before=before, teacher_accepted=0,
                  note='Fixed deterministic Actor; no optimizer; no independent test. '
                       'Driving failures are retained, not a storage-test failure.')
    write_json(out/'plan.json', dict(configuration=str(args.configuration.resolve()),
                                   manifest=str(args.manifest.resolve()), config=config))
    write_json(out/'report.json', report)
    started = time.monotonic()
    try:
        with (out/'ticks.jsonl').open('x') as ticks, (out/'transitions.jsonl').open('x') as transitions:
            for row in rows:
                e = FiveBehaviorEnvironment(ROOT/config['environment_configuration'])
                boundary = reset_selected(e, row, config['seed'])
                policy, propose = make_policy(state, config['seed'], jax.devices('cpu')[0], deterministic=True)
                selector = command_selector(read_json(ROOT/config['selector_configuration']))
                supplier = evaluation_supplier(Maneuver(row['mode']))
                metrics = EpisodeMetrics(row, e, ticks)
                while not (boundary.terminated or boundary.truncated):
                    observed = []
                    def observe(env, result, reward):
                        observed.append((result, reward.training))
                        metrics.observe(env, result, reward)
                    collected = collect_five_behavior_step(e, boundary, propose, selector, replay,
                                                           supplier, observe)
                    metrics.decisions += 1
                    metrics.adapter_changes += int(collected.selection['policy_action_changed'])
                    metrics.all_failed += int(collected.selection['selected_offset_m'] is None)
                    boundary = collected.step.boundary
                    transition = collected.transition
                    if transition is None:
                        raise ValueError('invalid transition; diagnostic storage validation failed')
                    np.testing.assert_array_equal(transition.raw_u, collected.policy_proposal.raw_u)
                    assert transition.delta_ticks == len(observed)
                    assert transition.delta_ticks == e.tick - transition.tick
                    np.testing.assert_allclose(transition.reward,
                        sum(.99**i * reward for i, (_, reward) in enumerate(observed)), rtol=0, atol=1e-12)
                    assert transition.bootstrap == (not (boundary.terminated or boundary.truncated))
                    for actual, expected in zip(pack_observation(transition.next_observation),
                                                pack_observation(boundary.sac_observation)):
                        np.testing.assert_array_equal(actual, expected)
                    assert transition.teacher_accepted is False
                    report['hold_transitions'] += int(transition.delta_ticks > 1)
                    report['physical_ticks'] += len(observed)
                    report['transitions'] += 1
                    transitions.write(json.dumps(dict(scene_id=row['scene_id'], tick=transition.tick,
                        delta_ticks=transition.delta_ticks, reward=transition.reward,
                        discount=transition.discount, bootstrap=transition.bootstrap,
                        terminated=transition.terminated, truncated=transition.truncated,
                        input_mode=int(np.argmax(transition.observation.features['command'][:5])),
                        next_mode=int(np.argmax(transition.next_observation.features['command'][:5]))))+'\n')
                    if e.tick % 20 == 0:
                        print(f"{row['mode']} tick {e.tick}/{row['remaining_ticks']} | replay {replay.size}", flush=True)
                    if e.tick > row['remaining_ticks']:
                        raise AssertionError('collection exceeded source horizon')
                report['episodes'].append(metrics.finish(e))
                write_json(out/'report.json', report)
                print(row['mode'], e.terminal_reason, 'episode finished', flush=True)
        assert replay.size == report['transitions']
        mode_counts = {m.value: len(ids) for m, ids in replay.mode_indices.items()}
        assert all(mode_counts.values())
        assert not replay.arrays['teacher_accepted'][:replay.size].any()
        batch = replay.sample(256)
        assert np.isfinite(batch['raw_u']).all() and np.isfinite(batch['reward']).all()
        save_checkpoint(out/'checkpoint', state, replay, versions,
                        dict(mode='COLLECTION_AUDIT_NOT_RESUMABLE_AS_TRAINING'), episode_boundary=True)
        restored, restored_replay, run_state = load_checkpoint(out/'checkpoint', state, versions,
                                                             replay_type=BalancedBehaviorReplay)
        assert digest(state) == digest(restored) == before
        for key in replay.arrays:
            np.testing.assert_array_equal(replay.arrays[key][:replay.size],
                                          restored_replay.arrays[key][:restored_replay.size])
        original_batch, restored_batch = replay.sample(256), restored_replay.sample(256)
        for key in ('raw_u', 'reward', 'delta_ticks', 'bootstrap'):
            np.testing.assert_array_equal(original_batch[key], restored_batch[key])
        report.update(status='COMPLETE', integration_passed=True,
                      replay_mode_counts=mode_counts, state_sha256_after=digest(state),
                      checkpoint_roundtrip=True, replay_rng_roundtrip=True,
                      elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        report.update(status='FAILED', error=f'{type(error).__name__}: {error}',
                      elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        write_json(out/'report.json', report)
    print('COLLECTION_VERIFIED_NOT_TRAINING_READY', out/'report.json', flush=True)


if __name__ == '__main__':
    main()
