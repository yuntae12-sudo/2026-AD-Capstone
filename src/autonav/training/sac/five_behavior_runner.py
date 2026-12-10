"""Opt-in native WOMD five-command SAC training, checkpointing and validation.

The high-level supplier is scripted. The stochastic SAC actor owns the raw
continuous action; the existing seven-fan adapter/checker/PD owns execution.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import time

import jax
import numpy as np

from autonav.contracts.observation import CoreObservation
from autonav.contracts.planning import Maneuver, Stage, Source, to_wire
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.planning.fan.configuration import command_selector as HybridFanSelector
from autonav.training.sac.checkpoint import save_checkpoint, load_checkpoint
from autonav.provenance import file_hash
from autonav.training.sac.five_behavior import BalancedBehaviorReplay, BehaviorCollectionCounts
from autonav.training.sac.five_behavior_collection import collect_five_behavior_step
from autonav.paths import repository_root
ROOT = repository_root()
from autonav.scenarios.five_behavior_manifest import MODES
from autonav.scenarios.five_behavior_manifest import NativeScenes, reset_selected
from autonav.io import read_json, write_json
from autonav.training.sac.configuration import load_configuration
from autonav.training.sac.provenance import experiment_versions
from autonav.training.sac.learner import initialize, update, update_checked
from autonav.training.sac.five_behavior_initialization import initialize_joint
from autonav.planning.sac.policy import Policy, proposal_from_action, tensor_observation


def replay_counts(replay):
    return {m.value: len(ids) for m, ids in replay.mode_indices.items()}


def ready(replay, warmup, minimum):
    return replay.size >= warmup and all(n >= minimum for n in replay_counts(replay).values())


@contextmanager
def graceful_stop():
    requested = []
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    def handler(signum, frame):
        if requested:
            raise KeyboardInterrupt('immediate stop; resume from the last completed checkpoint')
        requested.append(signum)
        print('중단 요청: 현재 episode를 마친 뒤 checkpoint를 저장합니다. 한 번 더 누르면 즉시 중단합니다.', flush=True)
    for s in old:
        signal.signal(s, handler)
    try:
        yield lambda: bool(requested)
    finally:
        for s, previous in old.items():
            signal.signal(s, previous)


def checkpoint_run(output, state, replay, versions, counts, policy, rng, progress, mode):
    path = output/'checkpoints'/f"episode-{progress['episodes']:06d}-update-{int(state.updates):07d}"
    run_state = dict(mode=mode, progress=dict(progress), counts=dict(counts.transitions),
        actual_ticks=dict(counts.actual_ticks), policy_rng=np.asarray(policy.rng).tolist(),
        scene_rng=rng.bit_generator.state)
    save_checkpoint(path, state, replay, versions, run_state, episode_boundary=True)
    write_json(output/'latest-checkpoint.json', dict(path=str(path),
        manifest_sha256=file_hash(path/'manifest.json'), episodes=progress['episodes'], updates=int(state.updates)))
    return path


def restore(path, template, versions, mode):
    state, replay, saved = load_checkpoint(path, template, versions, replay_type=BalancedBehaviorReplay)
    if saved['mode'] != mode:
        raise ValueError('smoke checkpoints cannot be resumed as production training')
    if int(state.bc_updates) or replay.arrays['teacher_accepted'][:replay.size].any():
        raise ValueError('joint run requires BC0/teacher0')
    return state, replay, saved


def train(configuration, manifest, output, *, smoke=False, resume=None):
    config, scenes, versions, preflight = prepare(configuration, manifest)
    if config.get('training_permitted') is False:
        raise ValueError('unqualified diagnostic configuration: training is disabled; inspect short-drive results')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('use a fresh output directory, including for resume: ' + str(output))
    device, cpu = jax.devices()[0], jax.devices('cpu')[0]
    mode = 'INTEGRATION_SMOKE_ONLY' if smoke else 'JOINT_TRAINING'
    minimum, warmup, target = (1, 5, 1) if smoke else (
        config['minimum_replay_per_mode'], config['warmup_transitions'], config['online_updates'])
    counts = BehaviorCollectionCounts()
    rng = np.random.default_rng(config['seed'])
    with jax.default_device(device):
        state = initialize_joint(config, restore_template=resume is not None)
    progress = dict(episodes=0, valid_transitions=0, updates=0, physical_ticks=0,
                    episodes_since_update=0, last_evaluation_update=0)
    if resume:
        with jax.default_device(device):
            state, replay, saved = restore(resume, state, versions, mode)
            state = jax.device_put(state, device)
        progress = dict(saved['progress'])
        counts.transitions, counts.actual_ticks = saved['counts'], saved['actual_ticks']
        rng.bit_generator.state = saved['scene_rng']
    else:
        replay = BalancedBehaviorReplay(1024 if smoke else config['replay_capacity'], config['seed'], versions)
    policy, propose = make_policy(state, config['seed'], device)
    if resume:
        with jax.default_device(device):
            policy.rng = jax.device_put(np.asarray(saved['policy_rng'], np.uint32), device)
    output.mkdir(parents=True)
    write_json(output/'plan.json', dict(configuration=config, configuration_path=str(Path(configuration).resolve()),
        manifest=str(scenes.path), versions=versions, mode=mode, resume=str(Path(resume).resolve()) if resume else None,
        device=str(device), warmup_target=warmup, update_target=target, minimum_replay_per_mode=minimum))
    write_json(output/'preflight.json', preflight)
    started = time.monotonic()
    report = dict(status='RUNNING', mode=mode, qualified=False, trained_ppo=False, bc_updates=0,
        traffic_semantics=versions.get('traffic_semantics',{'model':'log_replay'}),
        initialization=versions['initialization'],
        command_supplier='least_collected_unmasked_mode_v1',
        teacher_replay=0, pid=os.getpid(), warmup_target=warmup, update_target=target,
        coverage=preflight['coverage'], missing_validation_modes=preflight['missing_validation_modes'],
        versions=versions, resumed_from=str(resume) if resume else None)
    last_checkpoint = checkpoint_run(output, state, replay, versions, counts, policy, rng, progress, mode)
    def publish():
        report.update(**progress, elapsed_seconds=time.monotonic()-started,
            replay_size=replay.size, replay_by_mode=replay_counts(replay),
            collected_by_mode=dict(counts.transitions), actual_ticks_by_mode=dict(counts.actual_ticks),
            latest_checkpoint=str(last_checkpoint))
        write_json(output/'report.json', report)
    publish()
    try:
        with graceful_stop() as stopping, (output/'ticks.jsonl').open('x') as ticks, \
                (output/'decisions.jsonl').open('x') as decisions, \
                (output/'updates.jsonl').open('x') as updates, (output/'episodes.jsonl').open('x') as episodes:
            while int(state.updates) < target and not stopping():
                if progress['episodes'] >= config['maximum_episodes']:
                    raise RuntimeError('episode budget exhausted before requested SAC updates')
                row = scenes.choose(rng, counts.transitions, replay_counts(replay), minimum)
                selector = HybridFanSelector(read_json(ROOT/config['selector_configuration']))
                updates_before = int(state.updates)
                ticks_before = progress['physical_ticks']
                with jax.default_device(cpu):
                    e = FiveBehaviorEnvironment(ROOT/config['environment_configuration'])
                    boundary = reset_selected(e, row, config['seed'])
                    metrics = EpisodeMetrics(row, e, ticks)
                    while not (boundary.terminated or boundary.truncated):
                        cursor = replay.cursor
                        collected = collect_five_behavior_step(e, boundary, propose, selector, replay,
                            command_supplier=counts.select, tick_observer=metrics.observe)
                        boundary = collected.step.boundary
                        metrics.decision(collected)
                        t = collected.transition
                        log_decision(decisions, collected, row, cursor if t is not None else None)
                        if t is not None:
                            np.testing.assert_array_equal(replay.arrays['raw_u'][cursor], collected.policy_proposal.raw_u)
                            counts.record(t)
                            progress['valid_transitions'] += 1
                        progress['physical_ticks'] = ticks_before + sum(metrics.ticks.values())
                        if (t is not None and not stopping() and int(state.updates) < target
                                and ready(replay, warmup, minimum)):
                            with jax.default_device(device):
                                batch = jax.device_put(replay.sample(config['batch_size']), device)
                                state, values = (update_checked(state, batch) if smoke
                                                 else update(state, batch, replay.size))
                            policy.actor = state.actor
                            progress['updates'] = int(state.updates)
                            json_line(updates, dict(update=int(state.updates), **{
                                k: np.asarray(v).item() for k, v in values.items()}))
                        if progress['valid_transitions'] % 10 == 0:
                            publish()
                    json_line(episodes, metrics.finish(e))
                progress['episodes'] += 1
                progress['episodes_since_update'] = (0 if int(state.updates) > updates_before
                                                      else progress['episodes_since_update'] + 1)
                evaluation_due = (not smoke and not stopping() and int(state.updates) > 0 and
                    (int(state.updates)-progress['last_evaluation_update'] >= config['evaluation_every_updates']
                     or int(state.updates) == target))
                checkpoint_due = (progress['episodes'] % config['checkpoint_every_episodes'] == 0
                                  or int(state.updates) == target or stopping() or evaluation_due)
                if evaluation_due:
                    # Save the intended evaluation index before the episode checkpoint;
                    # failed validation is retained separately, never replayed into SAC.
                    progress['last_evaluation_update'] = int(state.updates)
                if checkpoint_due:
                    last_checkpoint = checkpoint_run(output, state, replay, versions, counts, policy, rng, progress, mode)
                publish()
                print(f"episode {progress['episodes']} | replay {replay.size}/{warmup} | "
                      f"SAC {int(state.updates)}/{target} | modes {counts.transitions}", flush=True)
                if evaluation_due:
                    evaluate_state(state, config, scenes, versions,
                        output/f'validation-update-{int(state.updates):07d}', device,
                        checkpoint=str(last_checkpoint), interrupt_requested=stopping)
                if progress['episodes_since_update'] >= config['maximum_episodes_without_update']:
                    if not checkpoint_due:
                        last_checkpoint = checkpoint_run(output, state, replay, versions, counts, policy, rng, progress, mode)
                    raise RuntimeError('no learner progress: inspect per-mode replay coverage and invalid samples')
            report['status'] = 'STOPPED_AT_EPISODE_BOUNDARY' if stopping() else 'COMPLETE'
            if smoke and report['status'] == 'COMPLETE':
                restored, restored_replay, saved = restore(last_checkpoint, state, versions, mode)
                for a, b in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored)):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                for key in replay.arrays:
                    np.testing.assert_array_equal(replay.arrays[key][:replay.size],
                                                  restored_replay.arrays[key][:restored_replay.size])
                assert saved['policy_rng'] == np.asarray(policy.rng).tolist()
                assert saved['counts'] == counts.transitions
                report['checkpoint_roundtrip_verified'] = True
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                      error=f'{type(exc).__name__}: {exc}',
                      resume_note='Resume only from latest-checkpoint.json; unfinished episode/log tail is not checkpointed.')
        raise
    finally:
        publish()
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return report

from autonav.training.sac.preflight import prepare
from autonav.planning.sac.inference import make_policy
from autonav.io import json_line
from autonav.evaluation.sac.metrics import EpisodeMetrics
from autonav.evaluation.sac.metrics import summarize_evaluation
from autonav.evaluation.sac.metrics import log_decision
from autonav.evaluation.sac.five_behavior import evaluation_supplier
from autonav.evaluation.sac.five_behavior import evaluate_state
from autonav.evaluation.sac.five_behavior import evaluate
