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
from autonav.planning.references.sac_command_reference import command_selector as HybridFanSelector
from autonav.training.sac.checkpoint import save_checkpoint, load_checkpoint, file_hash
from autonav.training.sac.five_behavior import BalancedBehaviorReplay, BehaviorCollectionCounts
from autonav.training.sac.five_behavior_collection import collect_five_behavior_step
from autonav.training.sac.five_behavior_data import ROOT, MODES, NativeScenes, read_json, write_json, load_configuration, experiment_versions, reset_selected
from autonav.training.sac.learner import initialize, update, update_checked
from autonav.training.sac.five_behavior_initialization import initialize_joint
from autonav.training.sac.policy import Policy, proposal_from_action, tensor_observation


def prepare(configuration, manifest):
    config = load_configuration(configuration)
    scenes = NativeScenes(manifest)
    versions = experiment_versions(manifest, configuration, config)
    coverage = scenes.coverage()
    missing = [m for m in MODES if not coverage['validation'][m]['unique_scenes']]
    return config, scenes, versions, dict(
        status='INPUTS_CHECKED_NOT_EXECUTED', coverage=coverage,
        missing_validation_modes=missing, full_five_mode_validation_available=not missing,
        selection_status=scenes.selection_status,
        selection_report_sha256=file_hash(Path(manifest).with_name('report.json')),
        runtime_reset_verified=False, policy_ticks=0, learner_updates=0,
        note='Raw SHA/scene/split/frame checked. Current native command and mask are checked again on every reset. Validation is development validation, not independent test.')


def replay_counts(replay):
    return {m.value: len(ids) for m, ids in replay.mode_indices.items()}


def ready(replay, warmup, minimum):
    return replay.size >= warmup and all(n >= minimum for n in replay_counts(replay).values())


def make_policy(state, seed, device, deterministic=False):
    with jax.default_device(device):
        policy = Policy(state.actor, seed, deterministic)

    def propose(e, token):
        with jax.default_device(device):
            raw = policy.action(e._boundary().sac_observation)
        return proposal_from_action(e, token, raw, version='five-behavior-joint-v1')

    return policy, propose


def evaluation_supplier(primary):
    """Keep the initial task through completion, then use legal KEEP/FOLLOW.

    Locks/HOLD and automatic completion/resume remain environment-owned. This
    supplier never reissues a completed lateral/STOP task merely to boost counts.
    """
    def select(e, boundary):
        available = {m for i, m in enumerate(Maneuver) if boundary.ppo_observation.action_mask[i]}
        if Maneuver.STOP in available:
            mode = Maneuver.STOP
        elif primary in (Maneuver.KEEP, Maneuver.FOLLOW) and primary in available:
            mode = primary
        else:
            mode = Maneuver.FOLLOW if Maneuver.FOLLOW in available else Maneuver.KEEP
        receipt, result = e.select(mode, boundary.token)
        if not receipt.accepted:
            raise ValueError('evaluation command rejected')
        return result
    return select


def json_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


class EpisodeMetrics:
    def __init__(self, row, environment, tick_stream):
        self.row = row
        self.stream = tick_stream
        self.ticks = Counter()
        self.sources = Counter()
        self.flags = Counter()
        self.reward = Counter()
        self.completed = set()
        self.stop_resumed = set()
        self.stop_restarted = set()
        self.awaiting_restart = set()
        self.stop_waiting_at_end = False
        self.decisions = self.rejected = self.adapter_changes = self.all_failed = 0
        self.invalid_ticks = 0
        self.traffic_trace=[]
        if getattr(environment,'traffic_experiment',None):
            from autonav.environment.five_behavior.reactive_rear import snapshot
            self.traffic_trace.append(snapshot(environment))
        self.initial_route = dict(route_id=environment.route.route_id,
            start_s=float(environment.route.start_s), goal_s=float(environment.route.goal_s),
            start_frame=row['start_frame'])

    def observe(self, e, result, reward):
        if getattr(e,'traffic_experiment',None):
            from autonav.environment.five_behavior.reactive_rear import snapshot
            self.traffic_trace.append(snapshot(e))
        command = result.executed_command_snapshot
        mode = command.draft.maneuver.value
        self.ticks[mode] += 1
        self.sources[result.source.value] += 1
        self.flags.update(result.event_flags)
        self.reward[mode] += float(reward.training)
        self.invalid_ticks += int(not result.sample_valid)
        if result.raw_proposal is not None:
            self.rejected += int(not result.check_result.valid)
        live = not (result.terminated or result.truncated)
        resumed = (mode == 'STOP' and live and e.command.draft.maneuver != Maneuver.STOP)
        completed = ((mode in ('MERGE', 'AVOID') and e.completion_event)
                     or (mode == 'STOP' and (e.feedback.stage == Stage.HOLD or resumed)))
        if completed:
            self.completed.add((mode, command.command_id))
        if resumed:
            self.stop_resumed.add(command.command_id)
            self.awaiting_restart.add(command.command_id)
        if live and e.command.draft.maneuver != Maneuver.STOP and e.ego.speed > e.settings['stop_speed_tolerance_mps']:
            self.stop_restarted.update(self.awaiting_restart)
            self.awaiting_restart.clear()
        self.stop_waiting_at_end = (e.feedback.stage == Stage.HOLD or
            (result.source == Source.HOLD and result.truncated and result.terminal_reason is not None
             and result.terminal_reason.value in ('RECORD_END', 'TIME_LIMIT')))
        if self.stream:
            stop_goal = command.draft.target_pose_world if mode == 'STOP' else None
            json_line(self.stream, dict(scene_id=e.token.scene_id, episode_uid=e.token.episode_uid,
                initial_mode=self.row['mode'], start_frame=self.row['start_frame'], tick=result.pre_token.sim_tick,
                command=to_wire(command), source=result.source.value, accepted=result.check_result.valid,
                check_reason=result.check_result.reason, flags=list(result.event_flags),
                reward_training=float(reward.training), reward_terms={k: float(v) for k, v in reward.terms.items()},
                check_diagnostics=asdict(result.check_result),
                speed_mps=float(e.ego.speed), stage=e.feedback.stage.value,
                ego_after_world_xy_m=e.ego.position.tolist(), ego_after_yaw_rad=float(e.ego.yaw),
                ego_after_length_m=float(e.ego.length), ego_after_width_m=float(e.ego.width),
                stop_goal_distance_m=(float(np.linalg.norm(e.ego.position-stop_goal[:2]))
                                      if stop_goal is not None else None),
                collision_contacts=list(getattr(e, '_actual_collision_contacts', ())),
                maneuver_completed=bool(completed), stop_resumed=bool(resumed),
                terminal_reason=result.terminal_reason.value if result.terminal_reason else None,
                sample_valid=result.sample_valid))

    def decision(self, collected):
        self.decisions += 1
        self.adapter_changes += int(collected.selection['policy_action_changed'])
        self.all_failed += int(collected.selection['selected_offset_m'] is None)

    def finish(self, e):
        return dict(scene_id=self.row['scene_id'], raw_sha256=self.row['raw_sha256'],
            start_frame=self.row['start_frame'], initial_mode=self.row['mode'],
            stop_classification=self.row['candidates'].get('STOP', {}).get('evidence', {}).get('classification'),
            episode_uid=e.token.episode_uid, initial_route=self.initial_route,
            terminal_reason=e.terminal_reason.value if e.terminal_reason else None,
            terminated=e.terminated, truncated=e.truncated,
            policy_decisions=self.decisions, physical_ticks=sum(self.ticks.values()),
            ticks_by_mode=dict(self.ticks), sources=dict(self.sources), flags=dict(self.flags),
            reward_by_mode=dict(self.reward), undiscounted_training_reward=sum(self.reward.values()),
            rejected_proposals=self.rejected, adapter_changes=self.adapter_changes,
            all_fan_failed_decisions=self.all_failed, invalid_ticks=self.invalid_ticks,
            completed_commands=dict(Counter(mode for mode, _ in self.completed)),
            stop_resume_commands=len(self.stop_resumed), stop_restarted_commands=len(self.stop_restarted),
            stop_waiting_at_end=self.stop_waiting_at_end,
            traffic_experiment=getattr(e,'traffic_experiment',None),traffic_trace=self.traffic_trace,
            command_transitions=list(e.transition_events))


def summarize_evaluation(episodes, coverage):
    summary = {}
    for mode in MODES:
        rows = [r for r in episodes if r['initial_mode'] == mode]
        n = len(rows)
        valid = [r for r in rows if not r.get('invalid_ticks', 0)]
        denominator = len(valid)
        summary[mode] = dict(status='EVALUATED' if n else 'NOT_EVALUATED', episodes=n,
            unique_scenes=len({r['scene_id'] for r in rows}), available_unique_scenes=coverage['validation'][mode]['unique_scenes'],
            scorable_episodes=denominator, invalid_data_episodes=n-denominator,
            route_goal_rate=sum(r['terminal_reason'] == 'ROUTE_GOAL' for r in valid)/denominator if denominator else None,
            collision_rate=sum(r['terminal_reason'] == 'COLLISION' for r in valid)/denominator if denominator else None,
            task_completion_rate=(sum(r['completed_commands'].get(mode, 0) > 0 for r in valid)/denominator
                                  if denominator and mode in ('MERGE', 'AVOID', 'STOP') else None),
            stop_restart_episodes=sum(r['stop_restarted_commands'] > 0 for r in rows) if mode == 'STOP' else None,
            stop_waiting_episodes=sum(r['stop_waiting_at_end'] for r in rows) if mode == 'STOP' else None,
            physical_ticks=sum(r['physical_ticks'] for r in rows),
            policy_decisions=sum(r['policy_decisions'] for r in rows),
            rejected_proposals=sum(r.get('rejected_proposals', 0) for r in rows),
            all_fan_failed_decisions=sum(r.get('all_fan_failed_decisions', 0) for r in rows),
            adapter_changes=sum(r.get('adapter_changes', 0) for r in rows),
            stop_subtypes=dict(Counter(r.get('stop_classification') or 'UNCLASSIFIED' for r in rows)) if mode == 'STOP' else None,
            terminal_reasons=dict(Counter(r['terminal_reason'] for r in rows)))
        if n != denominator:
            summary[mode]['status'] = 'DATA_ERRORS'
    return summary


def evaluate_state(state, config, scenes, versions, output, device, *, all_scenes=False,
                   checkpoint=None, interrupt_requested=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cpu = jax.devices('cpu')[0]
    _, propose = make_policy(state, config['seed'], device, deterministic=True)
    rows = scenes.evaluation_rows(None if all_scenes else config['evaluation_scenes_per_mode'])
    report = dict(status='RUNNING', scope='DEVELOPMENT_VALIDATION', qualified=False,
        traffic_semantics=versions.get('traffic_semantics',{'model':'log_replay'}),
        updates=int(state.updates), versions=versions, checkpoint=checkpoint,
        deterministic=True, trained_ppo=False, full_five_mode_evaluated=False,
        command_supplier='native_stop_priority_then_task_or_follow_keep_v1',
        episodes=[], expected_episodes=len(rows),
        note='Per initial commanded task; route goal and maneuver completion are separate. One start per scene/mode. Missing modes have null rates. No independent-test or Rule comparison claim.')
    write_json(output/'report.json', report)
    try:
        with (output/'ticks.jsonl').open('x') as ticks, (output/'decisions.jsonl').open('x') as decisions:
            for row in rows:
                selector = HybridFanSelector(read_json(ROOT/config['selector_configuration']))
                with jax.default_device(cpu):
                    e = FiveBehaviorEnvironment(ROOT/config['environment_configuration'])
                    boundary = reset_selected(e, row, config['seed'])
                    metrics = EpisodeMetrics(row, e, ticks)
                    while not (boundary.terminated or boundary.truncated):
                        if interrupt_requested and interrupt_requested():
                            raise KeyboardInterrupt('evaluation interrupted; training checkpoint is already saved')
                        collected = collect_five_behavior_step(e, boundary, propose, selector,
                            command_supplier=evaluation_supplier(Maneuver(row['mode'])), tick_observer=metrics.observe)
                        metrics.decision(collected)
                        log_decision(decisions, collected, row, None)
                        boundary = collected.step.boundary
                    report['episodes'].append(metrics.finish(e))
                report['by_mode'] = summarize_evaluation(report['episodes'], scenes.coverage())
                write_json(output/'report.json', report)
                print(f"validation {len(report['episodes'])}/{len(rows)} {row['mode']} {e.terminal_reason.value}", flush=True)
        report['status'] = 'COMPLETE'
        report['full_five_mode_evaluated'] = all(report['by_mode'][m]['scorable_episodes'] for m in MODES)
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED', error=str(exc))
        raise
    finally:
        report['by_mode'] = summarize_evaluation(report['episodes'], scenes.coverage())
        report['command_transition_counts_after_tick0'] = dict(Counter(
            f"{event['old']}->{event['new']}" for episode in report['episodes']
            for event in episode['command_transitions'] if event['tick'] > 0))
        write_json(output/'report.json', report)
    return report


def log_decision(stream, collected, row, replay_index):
    t = collected.transition
    json_line(stream, dict(scene_id=row['scene_id'], start_frame=row['start_frame'], initial_mode=row['mode'],
        episode_uid=collected.policy_proposal.observation_token.episode_uid,
        tick=collected.policy_proposal.generated_tick,
        policy_raw_u=collected.policy_proposal.raw_u.tolist(),
        submitted_raw_u=collected.submitted_proposal.raw_u.tolist(),
        submitted_xy=collected.submitted_proposal.xy_world.tolist(), selection=collected.selection,
        transition_inserted=t is not None and replay_index is not None, replay_index=replay_index,
        delta_ticks=t.delta_ticks if t else None, reward=t.reward if t else None,
        discount=t.discount if t else None, bootstrap=t.bootstrap if t else None))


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


def evaluate(configuration, manifest, checkpoint, output, *, all_scenes=False):
    config, scenes, versions, _ = prepare(configuration, manifest)
    device = jax.devices()[0]
    with jax.default_device(device):
        template = initialize_joint(config, restore_template=True)
        # Evaluation needs weights, not an additional 600 MB replay allocation.
        from flax import serialization
        meta = read_json(Path(checkpoint)/'manifest.json')
        if meta['versions'] != versions or not meta['episode_boundary']:
            raise ValueError('incompatible checkpoint for evaluation')
        if file_hash(Path(checkpoint)/'learner.msgpack') != meta['hashes']['learner.msgpack']:
            raise ValueError('learner checksum mismatch')
        state = serialization.from_bytes(template, (Path(checkpoint)/'learner.msgpack').read_bytes())
        state = jax.device_put(state, device)
    return evaluate_state(state, config, scenes, versions, output, device,
                          all_scenes=all_scenes, checkpoint=str(Path(checkpoint).resolve()))
