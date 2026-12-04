#!/usr/bin/env python3
"""Plan, integration-test, or run a separate 1000-update hybrid SAC pilot."""
from autonav.paths import repository_root
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cuda,cpu')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
ROOT = repository_root()

from scripts.evaluation import sac_evaluation_progress as evaluation_progress


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_start(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()[19]
    except (FileNotFoundError,ProcessLookupError,IndexError):
        return None


def build_plan(configuration, output):
    config_path = Path(configuration).resolve()
    config = read(config_path)
    output = Path(output).resolve()
    if output.exists() or not output.is_relative_to((ROOT / 'outputs').resolve()):
        raise ValueError('output must be a new directory below outputs')
    if (config['scope'] != 'HYBRID_SAC_RAW_ACTION_ADAPTER_PILOT'
            or config['action_semantics'] != 'policy_gaussian_before_hybrid_adapter_v1'
            or config['warmup_transitions'] != 5000 or config['batch_size'] != 256
            or config['online_updates'] != 1000 or config['replay_capacity'] < 6000
            or config['initialization'] != 'transfer_actor_only_fresh_critics_optimizers_alpha'):
        raise ValueError('unsupported pilot protocol')
    source = (ROOT / config['actor_source']).resolve()
    report = read(source / 'report.json')
    arm = report['arms']['online']
    if report['status'] != 'COMPLETE' or sha(source / 'online-learner.msgpack') != arm['learner_sha256']:
        raise ValueError('source model incomplete or mismatched')
    manifest = (ROOT / config['manifest']).resolve()
    selector = (ROOT / config['selector_configuration']).resolve()
    recipe = read(selector)
    if (recipe['total_candidates'] != 7 or recipe['reward_ttc_threshold_s'] != 3
            or recipe['road_margin_m'] != .1 or recipe['collision_margin_m'] != .3):
        raise ValueError('pilot does not change candidate count, reward or safety settings')
    jobs = []
    for label, directory in [('before', output/'before'), ('after', output)]:
        jobs.append(dict(name=f'{label}-unadapted', command=[sys.executable,
            str(ROOT/'scripts/evaluation/evaluate_sac_short_updates.py'),'--diagnostic',str(directory),
            '--manifest',str(manifest),'--variant','online','--labels','updated',
            '--scenes',*config['evaluation_scenes'],'--output',str(output/f'{label}-unadapted-evaluation')]))
        for scene in config['evaluation_scenes']:
            for provider in ['fixed_keep','fixed_follow']:
                jobs.append(dict(name=f'{label}-hybrid-{scene}-{provider}',command=[sys.executable,
                    str(ROOT/'scripts/evaluation/evaluate_sac_fan_recovery.py'),'--diagnostic',str(directory),
                    '--manifest',str(manifest),'--configuration',str(selector),'--scene',scene,
                    '--provider',provider,'--output',str(output/f'{label}-hybrid-{scene}-{provider}')]))
    return dict(status='PLANNED_NOT_RUNNING', scope=config['scope'], configuration=config,
                configuration_path=str(config_path), configuration_sha256=sha(config_path),
                output=str(output), source=str(source), manifest=str(manifest), selector=str(selector),
                source_learner_sha256=arm['learner_sha256'], manifest_sha256=sha(manifest),
                selector_sha256=sha(selector), inherited_actor_updates=report['updates'],
                fresh_critic_updates=0, fresh_replay_size=0, bc_updates=0, teacher_replay=0,
                new_valid_transitions=6000, new_sac_updates=1000,
                evaluation_jobs=jobs, evaluation_jobs_auto_started=False,
                observation_note='Original CoreObservation shapes; recovery hysteresis is separately logged, not an added policy input.',
                evaluation_plan=dict(scenes=config['evaluation_scenes'], providers=['fixed_keep','fixed_follow'],
                    compare=['before/after actor under the same adapter', 'unadapted actor outputs', 'retained Rule reference'],
                    metrics=['success','collision','rejection','braking','stationary','return','adapter_intervention']),
                resume='No exact mid-episode resume. Never reuse pure-environment replay under the new adapter.')


def status(directory):
    if not (Path(directory) / 'report.json').exists():
        print('WAITING_FOR_RUN: no report yet; status does not start training')
        return
    r = read(Path(directory) / 'report.json')
    warm = r.get('warmup_collected', 0)
    updates = r.get('updates', 0)
    def bar(value, total):
        done = min(28, int(28 * value / total))
        return '[' + '#' * done + '-' * (28 - done) + f'] {value}/{total} ({100*value/total:.1f}%)'
    running = r['status'] == 'RUNNING'
    live = r.get('process_start_ticks') is not None and process_start(r.get('pid')) == r['process_start_ticks']
    print('PROCESS_NOT_RUNNING (last saved RUNNING)' if running and not live else r['status'])
    print('self warmup ', bar(warm, r['warmup_target']))
    print('SAC updates ', bar(updates, r['update_target']))
    print('mode:', r['mode'], '| Gaussian policy actions stored before adapter | not a stability verdict')
    elapsed = r.get('elapsed_seconds', 0)
    print(f"elapsed {elapsed / 60:.1f} min | episodes {r.get('episodes', 0)} | "
          f"adapter interventions {r.get('adapter_interventions', 0)}")
    if r.get('error'):
        print('error:', r['error'])
    evaluation = Path(directory) / 'evaluation-progress.json'
    if evaluation.exists():
        print('\n'.join(evaluation_progress.render_lines(evaluation_progress.display_snapshot(directory))))


def inspect_inputs(plan):
    """Read-only data/model audit before creating a training directory."""
    import numpy as np
    from flax import serialization
    from autonav.training.sac.runtime import selected_scenes
    from autonav.planning.fan.sac_fan_selector import HybridFanSelector

    for path, expected in [
        (plan['configuration_path'], plan['configuration_sha256']),
        (Path(plan['source']) / 'online-learner.msgpack', plan['source_learner_sha256']),
        (plan['manifest'], plan['manifest_sha256']),
        (plan['selector'], plan['selector_sha256']),
    ]:
        if sha(path) != expected:
            raise ValueError('planned input changed before execution: ' + str(path))
    HybridFanSelector(read(plan['selector']))
    state = serialization.msgpack_restore((Path(plan['source']) / 'online-learner.msgpack').read_bytes())
    if int(state['bc_updates']) != 0 or int(state['updates']) != plan['inherited_actor_updates']:
        raise ValueError('requires a BC0 source with matching learner counters')
    # Only actor parameters are transferred; reject corrupt actor leaves now.
    def finite_leaves(node):
        if isinstance(node, dict):
            return all(finite_leaves(value) for value in node.values())
        return bool(np.isfinite(np.asarray(node)).all())
    if not finite_leaves(state['actor']['params']):
        raise ValueError('source actor contains nonfinite parameters')
    rows = {split: selected_scenes(Path(plan['manifest']), split)
            for split in ('train', 'validation')}
    counts = {split: {provider: sum(r['provider'] == provider for r, _ in items)
                     for provider in ('fixed_keep', 'fixed_follow')}
              for split, items in rows.items()}
    if not all(counts['train'].values()):
        raise ValueError('both KEEP and FOLLOW training scenes are required')
    for scene in plan['configuration']['evaluation_scenes']:
        for provider in ('fixed_keep', 'fixed_follow'):
            if sum((r['scene_id'], r['provider']) == (scene, provider)
                   for r, _ in rows['validation']) != 1:
                raise ValueError('missing or ambiguous evaluation scene/provider')
    train_ids = {r['scene_id'] for r, _ in rows['train']}
    validation_ids = {r['scene_id'] for r, _ in rows['validation']}
    if train_ids & validation_ids:
        raise ValueError('scene appears in both train and validation')
    return dict(status='INPUTS_CHECKED_NOT_TRAINED', scene_provider_counts=counts,
                unique_train_scenes=len(train_ids), unique_validation_scenes=len(validation_ids),
                source_actor_finite=True, source_bc_updates=0,
                modes=['KEEP', 'FOLLOW'], unsupported_modes=['MERGE', 'AVOID', 'STOP'])


def record_evaluation_progress(output, plan, progress, terminal, force=False):
    value = evaluation_progress.snapshot(output, plan=plan, progress=progress)
    for key in ('completed_episodes', 'total_episodes', 'elapsed_seconds', 'remaining_seconds',
                'progress_fraction', 'current_job_completed_episodes', 'current_job_total_episodes',
                'current_phase', 'eta_basis'):
        progress[key] = value[key]
    progress['updated_at_unix'] = time.time()
    evaluation_progress.write_report(output / 'evaluation-progress.json', progress)
    terminal.show(value, force=force)


def run_evaluation_job(job, output, plan, progress, terminal):
    """Wait in the foreground, keeping the terminal and saved progress current."""
    started = time.monotonic()
    child = None
    try:
        with (output / (job['name'] + '.log')).open('x') as log:
            child = subprocess.Popen(job['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            progress['child_pid'] = child.pid
            while child.poll() is None:
                record_evaluation_progress(output, plan, progress, terminal)
                time.sleep(1.)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, job['command'])
    except BaseException:
        # Only the child created by this invocation is controlled here.
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        raise
    finally:
        progress.pop('child_pid', None)
    return time.monotonic() - started


def render_gifs(directory, stride=2, rule_reference=None):
    """Foreground export using the Python saved by training; no new rollouts."""
    output = Path(directory).resolve()
    if not output.is_relative_to((ROOT / 'outputs').resolve()):
        raise ValueError('render directory must be below outputs')
    plan = read(output / 'plan.json')
    progress = read(output / 'evaluation-progress.json')
    if progress.get('status') != 'COMPLETE':
        raise ValueError('evaluation must complete before GIF export')
    current = evaluation_progress.read_json(output / 'gif-progress.json')
    if current.get('status') == 'RUNNING' and evaluation_progress.process_alive(current):
        raise RuntimeError('GIF export is already running; use evaluate-status --watch')
    command = [plan['evaluation_jobs'][0]['command'][0], str(ROOT / 'scripts/visualization/render_sac_evaluation.py'),
               '--output', str(output), '--stride', str(stride)]
    if rule_reference is not None:
        command += ['--rule-reference', str(Path(rule_reference).resolve())]
    progress.update(media_requested=True, media_status='RUNNING')
    evaluation_progress.write_report(output / 'evaluation-progress.json', progress)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def stop_render(signum, frame):
        raise KeyboardInterrupt('SIGTERM requested; stop this foreground GIF export')
    signal.signal(signal.SIGTERM, stop_render)
    try:
        subprocess.run(command, cwd=ROOT, check=True)
        progress['media_status'] = 'COMPLETE'
        progress.pop('media_error', None)
    except BaseException as exc:
        progress.update(media_status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                        media_error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        evaluation_progress.write_report(output / 'evaluation-progress.json', progress)


def evaluate(directory, make_gifs=True, gif_stride=2, rule_reference=None):
    """Run comparison evaluations, with live progress; never start new training."""

    output = Path(directory).resolve()
    if not output.is_relative_to((ROOT / 'outputs').resolve()):
        raise ValueError('evaluation directory must be below outputs')
    source = read(output / 'report.json')
    if source['status'] != 'COMPLETE' or source['mode'] != 'HYBRID_SAC_PILOT':
        raise ValueError('evaluation requires a completed full pilot, not an integration test')
    plan = read(output / 'plan.json')
    if Path(plan['output']).resolve() != output:
        raise ValueError('evaluation plan output mismatch')
    for path, expected in [
        (output / 'online-learner.msgpack', source['arms']['online']['learner_sha256']),
        (plan['manifest'], plan['manifest_sha256']),
        (plan['selector'], plan['selector_sha256']),
    ]:
        if sha(path) != expected:
            raise ValueError('evaluation source checksum mismatch')
    previous = evaluation_progress.read_json(output / 'evaluation-progress.json')
    if previous.get('status') == 'RUNNING' and evaluation_progress.process_alive(previous):
        raise RuntimeError('평가가 이미 실행 중입니다. 새로 실행하지 말고 evaluate-status --watch --output ' + str(output) + ' 으로 확인하세요.')
    if previous.get('status') == 'COMPLETE':
        if (previous.get('learner_sha256') != source['arms']['online']['learner_sha256']
                or previous.get('manifest_sha256') != plan['manifest_sha256']):
            raise ValueError('completed evaluation belongs to another model or manifest')
        evaluation_progress.inspect(output)
        print('이미 완료한 평가 결과를 유지합니다. 새 평가를 실행하지 않았습니다.', flush=True)
        if make_gifs:
            render_gifs(output, gif_stride, rule_reference)
        return
    # Refuse all existing outputs before changing the prior progress record.
    for job in plan['evaluation_jobs']:
        target = evaluation_progress.job_directory(job, output)
        log_path = output / (job['name'] + '.log')
        if log_path.resolve().parent != output:
            raise ValueError('invalid evaluation job name')
        if target.exists() or log_path.exists():
            raise FileExistsError(f'{target}: preserve existing evaluation and logs; inspect them before rerunning')
    expected_total = sum(evaluation_progress.expected_episodes(job) for job in plan['evaluation_jobs'])
    if not expected_total:
        raise ValueError('no evaluation episodes in the saved plan')
    progress = dict(status='RUNNING', scope='HYBRID_PILOT_DEVELOPMENT_EVALUATION',
                    qualified=False, jobs=[], total_jobs=len(plan['evaluation_jobs']),
                    learner_sha256=source['arms']['online']['learner_sha256'],
                    manifest_sha256=plan['manifest_sha256'], pid=os.getpid(),
                    process_start_ticks=process_start(os.getpid()),
                    started_at_unix=time.time(), total_episodes=expected_total,
                    media_requested=make_gifs, media_status='WAITING' if make_gifs else 'SKIPPED')
    terminal = evaluation_progress.TerminalProgress()
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def stop_evaluation(signum, frame):
        raise KeyboardInterrupt('SIGTERM requested; stop this evaluation child')
    signal.signal(signal.SIGTERM, stop_evaluation)
    try:
        record_evaluation_progress(output, plan, progress, terminal, force=True)
        for job in plan['evaluation_jobs']:
            target = evaluation_progress.job_directory(job, output)
            progress['current_job'] = job['name']
            record_evaluation_progress(output, plan, progress, terminal, force=True)
            elapsed = run_evaluation_job(job, output, plan, progress, terminal)
            result = read(target / 'report.json')
            if result['status'] != 'COMPLETE':
                raise ValueError('evaluation did not complete: ' + job['name'])
            episodes = evaluation_progress.completed_episodes(result)
            if episodes != evaluation_progress.expected_episodes(job):
                raise ValueError('evaluation episode count mismatch: ' + job['name'])
            progress['jobs'].append(dict(name=job['name'], report=str(target / 'report.json'),
                                         elapsed_seconds=elapsed, episodes=episodes))
            record_evaluation_progress(output, plan, progress, terminal, force=True)
        progress['status'] = 'COMPLETE'
    except BaseException as exc:
        progress.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                        error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        # elapsed_time uses this saved value after completion or interruption.
        progress['elapsed_seconds'] = max(0., time.time() - progress['started_at_unix'])
        signal.signal(signal.SIGTERM, previous_sigterm)
        record_evaluation_progress(output, plan, progress, terminal, force=True)
    if make_gifs:
        render_gifs(output, gif_stride, rule_reference)


def execute(plan, smoke=False):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    import numpy as np
    from flax import serialization
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.planning.sac.critic_factory import diagnostic_critic
    from autonav.planning.sac.legacy_inference import model_proposer
    from autonav.contracts.observation import CoreObservation
    from autonav.planning.sac.policy import tensor_observation
    from autonav.training.sac.learner import initialize, update, update_checked
    from autonav.training.sac.runtime import selected_scenes, versions, write_report
    from autonav.training.sac.replay import Replay
    from autonav.training.sac.hybrid_collection import collect_hybrid_step, ACTION_SEMANTICS
    from autonav.planning.fan.sac_fan_selector import HybridFanSelector
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.womd20 import parse_scenario

    preflight = inspect_inputs(plan)
    configuration = plan['configuration']
    output, source = Path(plan['output']), Path(plan['source'])
    source_report = read(source / 'report.json')
    arm = dict(source_report['arms']['online'])
    source_state = serialization.msgpack_restore((source / 'online-learner.msgpack').read_bytes())
    if source_state['bc_updates'] != 0:
        raise ValueError('requires BC0 actor origin')
    cpu = jax.devices('cpu')[0]
    accelerators = [d for d in jax.devices() if d.platform != 'cpu']
    device = accelerators[0] if accelerators else cpu
    with jax.default_device(device):
        state = initialize(tensor_observation(CoreObservation.empty()), configuration['seed'],
                           actor=diagnostic_actor(arm, restoring=True), critic=diagnostic_critic(arm, restoring=True))
        params = serialization.from_state_dict(state.actor.params, source_state['actor']['params'])
        params = jax.device_put(params, device)
        for a,b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(source_state['actor']['params'])):
            np.testing.assert_array_equal(np.asarray(a), b)
        state = state.replace(actor=state.actor.replace(params=params))
        policy, proposer = model_proposer(state.actor, configuration['seed'], False, device)
    version = versions(Path(plan['manifest']))
    replay_version = dict(**version, action_semantics=ACTION_SEMANTICS,
                          selector_configuration_sha256=plan['selector_sha256'])
    replay = Replay(128 if smoke else configuration['replay_capacity'], seed=configuration['seed'], versions=replay_version)
    selector = HybridFanSelector(read(plan['selector']))
    rows = selected_scenes(Path(plan['manifest']), 'train')
    groups = {provider: [(row,path) for row,path in rows if row['provider']==provider]
              for provider in ['fixed_keep','fixed_follow']}
    rng = np.random.default_rng(configuration['seed'])
    warmup = 64 if smoke else configuration['warmup_transitions']
    target_updates = 1 if smoke else configuration['online_updates']
    total = warmup if smoke else warmup + target_updates
    output.mkdir(parents=True)
    write_report(output / 'plan.json', plan)
    write_report(output / 'preflight.json', preflight)
    (output / 'initial-learner.msgpack').write_bytes(serialization.to_bytes(state))
    arm.update(status='RUNNING', updates=0)
    report = dict(status='RUNNING', scope=configuration['scope'], qualified=False, seed=configuration['seed'],
                  mode='INTEGRATION_TEST_ONLY' if smoke else 'HYBRID_SAC_PILOT', versions=version,
                  source_learner_sha256=plan['source_learner_sha256'], inherited_actor_updates=plan['inherited_actor_updates'],
                  initialization=configuration['initialization'], initial_replay_size=0, bc_updates=0, teacher_replay=0,
                  action_semantics=ACTION_SEMANTICS, device=str(device), warmup_target=warmup,
                  update_target=target_updates, warmup_collected=0, updates=0, valid_transitions=0,
                  adapter_interventions=0, failed_fan_ticks=0, episodes=0, arms={'online':arm},
                  collected_by_provider={'fixed_keep': 0, 'fixed_follow': 0},
                  elapsed_seconds=0.0,
                  script_sha256=sha(__file__), selector_configuration_sha256=plan['selector_sha256'],
                  policy_observation=plan['observation_note'], pid=os.getpid(), process_start_ticks=process_start(os.getpid()),
                  note='Actor-only transfer; fresh critics/targets/optimizers/alpha and fresh self replay. Pure-SAC experiment remains separate. Smoke uses the integration math entry, never production warmup eligibility.')
    write_report(output / 'report.json', report)
    before = output / 'before'
    before.mkdir()
    (before / 'online-learner.msgpack').write_bytes((output/'initial-learner.msgpack').read_bytes())
    write_report(before/'report.json',dict(report,status='COMPLETE',mode='ACTOR_BEFORE_PILOT',
        arms={'online':dict(arm,status='COMPLETE',updates=0,learner_sha256=sha(before/'online-learner.msgpack'))}))
    environment = None
    started = time.monotonic()
    invalid_in_a_row = 0
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def stop_requested(signum, frame):
        raise KeyboardInterrupt('SIGTERM requested; saving collected state')
    signal.signal(signal.SIGTERM, stop_requested)
    try:
        with (output / 'ticks.jsonl').open('w') as ticks, (output / 'updates.jsonl').open('w') as updates:
            while replay.size < total:
                # Integration covers both modes, even if KEEP lasts more than 32 ticks.
                switch_smoke_provider = (smoke and replay.size >= 32
                                         and provider == 'fixed_keep') if environment is not None else False
                if environment is None or boundary.terminated or boundary.truncated or switch_smoke_provider:
                    provider = 'fixed_keep' if report['episodes'] % 2 == 0 else 'fixed_follow'
                    if smoke:
                        provider = 'fixed_keep' if replay.size < 32 else 'fixed_follow'
                    candidates = groups[provider]
                    row,path = candidates[int(rng.integers(len(candidates)))]
                    with jax.default_device(cpu):
                        environment = SACPlanningEnvironment()
                        boundary = environment.reset(parse_scenario(path.read_bytes()), seed=configuration['seed'], provider_spec=provider)
                    report['episodes'] += 1
                with jax.default_device(cpu):
                    collected = collect_hybrid_step(environment, boundary, proposer, selector, replay)
                step = collected.step
                boundary = step.boundary
                report['adapter_interventions'] += int(collected.selection['policy_action_changed'])
                report['failed_fan_ticks'] += int(collected.selection['selected_offset_m'] is None)
                t = collected.transition
                if t is None:
                    invalid_in_a_row += 1
                    if invalid_in_a_row >= 100:
                        raise RuntimeError('100 consecutive invalid samples; stopping instead of collecting forever')
                else:
                    invalid_in_a_row = 0
                    report['collected_by_provider'][provider] += 1
                ticks.write(json.dumps(dict(scene_id=environment.token.scene_id, episode_uid=environment.token.episode_uid,
                    tick=collected.policy_proposal.generated_tick, provider=provider,
                    policy_raw_u=collected.policy_proposal.raw_u.tolist(),
                    submitted_raw_u=step.result.raw_proposal.raw_u.tolist(),
                    submitted_xy=step.result.raw_proposal.xy_world.tolist(),
                    selected_offset_m=collected.selection['selected_offset_m'],
                    recovery_before=collected.selection['recovery_mode_before'], recovery_after=collected.selection['recovery_mode_after'],
                    policy_action_changed=collected.selection['policy_action_changed'],
                    source=step.result.source.value, accepted=step.result.check_result.valid,
                    reason=step.result.check_result.reason, reward=step.reward.training,
                    transition_inserted=t is not None, bootstrap=t.bootstrap if t else None,
                    command_id=environment.command.command_id,
                    target_agent_id=environment.command.draft.target_agent_id,
                    terminated=step.result.terminated, truncated=step.result.truncated))+'\n')
                should_update = (not smoke and replay.size > warmup) or (smoke and replay.size == total)
                if should_update and t is not None:
                    with jax.default_device(device):
                        batch = replay.sample(configuration['batch_size'])
                        state, metrics = (update_checked(state,batch) if smoke else update(state,batch,replay.size))
                    metrics = {k:(bool(np.asarray(v)) if np.asarray(v).dtype==bool else float(np.asarray(v))) for k,v in metrics.items()}
                    if not metrics['state_finite'] or not all(np.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError('nonfinite SAC integration; stop')
                    updates.write(json.dumps(dict(update=int(state.updates),**metrics))+'\n')
                    policy.actor = state.actor
                report.update(valid_transitions=replay.size, warmup_collected=min(warmup,replay.size),
                              updates=int(state.updates), elapsed_seconds=time.monotonic()-started)
                report['arms']['online']['updates'] = int(state.updates)
                if replay.size % 10 == 0:
                    write_report(output / 'report.json', report)
                    print(f"{'WARMUP' if replay.size <= warmup else 'UPDATING'} "
                          f"self experience {min(replay.size,warmup)}/{warmup} "
                          f"({100*min(replay.size,warmup)/warmup:.1f}%) | "
                          f"SAC {int(state.updates)}/{target_updates} "
                          f"({100*int(state.updates)/target_updates:.1f}%) | "
                          f"elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
            assert int(state.updates) == target_updates and int(state.bc_updates) == 0
            assert not np.any(replay.arrays['teacher_accepted'][:replay.size])
            # Flush before final action audit; the records are checked below.
            ticks.flush(); updates.flush()
            action_rows = 0
            with (output/'ticks.jsonl').open() as stream:
                for line in stream:
                    recorded = json.loads(line)
                    if recorded['transition_inserted']:
                        np.testing.assert_array_equal(np.asarray(recorded['policy_raw_u']),replay.arrays['raw_u'][action_rows])
                        action_rows += 1
            assert action_rows == replay.size
            report.update(status='COMPLETE', replay_raw_action_audit=True)
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        report.update(valid_transitions=replay.size, warmup_collected=min(warmup,replay.size),
                      updates=int(state.updates), elapsed_seconds=time.monotonic()-started)
        (output / 'online-learner.msgpack').write_bytes(serialization.to_bytes(state))
        replay.save(output / 'replay.npz')
        write_report(output/'run-state.json',dict(policy_rng=np.asarray(policy.rng).tolist(),scene_rng=rng.bit_generator.state,
                                               note='No exact mid-episode resume; environment state is not restored by this runner.'))
        report['arms']['online'].update(status=report['status'], updates=int(state.updates), learner_sha256=sha(output/'online-learner.msgpack'))
        write_report(output / 'report.json', report)
    print(json.dumps(dict(status=report['status'],mode=report['mode'],updates=report['updates'],valid=report['valid_transitions'])),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','check','smoke','run','status','evaluate','evaluate-status','render-gifs'])
    p.add_argument('--configuration',type=Path,default=ROOT/'configs/experiments/sac_hybrid_pilot_v1.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--watch',action='store_true',help='evaluate-status: read-only live monitoring')
    p.add_argument('--no-gifs',action='store_true',help='evaluate: only evaluate, skip GIF export')
    p.add_argument('--gif-stride',type=int,default=2,help='GIF frame stride (physical playback time is preserved)')
    p.add_argument('--rule-reference',type=Path,help='saved Rule-Based baseline directory for GIF comparisons')
    args=p.parse_args()
    if args.watch and args.command != 'evaluate-status':
        p.error('--watch is only supported by evaluate-status')
    if args.gif_stride < 1:
        p.error('--gif-stride must be positive')
    if args.command=='render-gifs':
        render_gifs(args.output,args.gif_stride,args.rule_reference)
        return
    if args.command=='evaluate-status':
        evaluation_progress.inspect(args.output, watch=args.watch)
        return
    if args.command=='status':
        status(args.output)
        return
    if args.command=='evaluate':
        evaluate(args.output,make_gifs=not args.no_gifs,gif_stride=args.gif_stride,rule_reference=args.rule_reference)
        return
    plan=build_plan(args.configuration,args.output)
    if args.command=='plan':
        print(json.dumps(plan,indent=2))
        return
    if args.command=='check':
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        import jax
        checked = inspect_inputs(plan)
        checked['devices'] = [str(d) for d in jax.devices()]
        print(json.dumps(checked, indent=2))
        return
    execute(plan,smoke=args.command=='smoke')


if __name__=='__main__':main()
