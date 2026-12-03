"""Five-behavior SAC validation episodes and evaluation reports."""

from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.evaluation.sac.metrics import EpisodeMetrics, log_decision, summarize_evaluation
from autonav.planning.fan.configuration import command_selector as HybridFanSelector
from autonav.planning.sac.inference import make_policy
from autonav.provenance import file_hash
from autonav.training.sac.five_behavior_collection import collect_five_behavior_step
from autonav.scenarios.five_behavior_manifest import MODES, reset_selected
from autonav.paths import repository_root
from autonav.io import read_json, write_json
from autonav.training.sac.five_behavior_initialization import initialize_joint
from autonav.training.sac.preflight import prepare
from collections import Counter
from pathlib import Path
import jax

ROOT = repository_root()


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
