#!/usr/bin/env python3
"""Matched, fixed-weight pilot comparisons. No training, replay or server startup.

rule-reference means the existing command reference with zero learned residual;
it is explicitly not the historical KEEP/FOLLOW-only Frenet teacher.
"""
from autonav.paths import repository_root
import argparse
import os
from pathlib import Path
import sys

ROOT = repository_root()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--arm', choices=['initial', 'trained', 'rule-reference'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--conditions', nargs='+')
    p.add_argument('--residual-speed-trial', action='store_true',
                   help='Separate candidate speed-budget diagnostic; not a trained model.')
    p.add_argument('--current-lane-bounds-trial', action='store_true',
                   help='Separate current-lane front/rear generation constraints diagnostic.')
    a = p.parse_args()
    if a.output.exists():
        p.error('use a fresh output directory')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_ENABLE_X64'] = 'true'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import hashlib
    import time
    import numpy as np
    from types import SimpleNamespace
    from flax import serialization
    from autonav.contracts.planning import Maneuver
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.road_geometry import project
    from autonav.planning.fan.configuration import command_selector
    from autonav.training.sac.preflight import prepare
    from autonav.evaluation.sac.metrics import EpisodeMetrics, log_decision
    from autonav.evaluation.sac.five_behavior import evaluation_supplier
    from autonav.io import json_line
    from autonav.io import read_json, write_json
    from autonav.scenarios.five_behavior_manifest import reset_selected
    from autonav.training.sac.five_behavior_initialization import initialize_joint
    from autonav.training.sac.five_behavior import reward_for_tick
    from autonav.planning.sac.policy import Policy, proposal_from_action
    from autonav.provenance import file_hash
    from autonav.evaluation.sac.drive_context import drive_context

    run = a.run.resolve()
    saved = read_json(run/'report.json')
    plan = read_json(run/'plan.json')
    config, scenes, versions, _ = prepare(plan['configuration_path'], plan['manifest'])
    if saved['status'] != 'COMPLETE' or saved['versions'] != versions:
        raise ValueError('completed pilot with identical runtime/configuration required')
    source_eval = read_json(run/'validation-update-0001000/report.json')
    keys = lambda r: f"{r['scene_id']}:{r['start_frame']}:{r.get('mode', r.get('initial_mode'))}"
    selected = [keys(e) for e in source_eval['episodes']]
    if a.conditions:
        if len(set(a.conditions)) != len(a.conditions) or not set(a.conditions).issubset(selected):
            p.error('conditions must be distinct members of the actual final validation')
        selected = a.conditions
    pool = {keys(r): r for r in scenes.rows if r['split'] == 'validation'}
    state = initialize_joint(config)
    checkpoint = None
    if a.arm == 'trained':
        checkpoint = Path(saved['latest_checkpoint'])
        meta = read_json(checkpoint/'manifest.json')
        if meta['versions'] != versions or file_hash(checkpoint/'learner.msgpack') != meta['hashes']['learner.msgpack']:
            raise ValueError('checkpoint provenance mismatch')
        state = serialization.from_bytes(state, (checkpoint/'learner.msgpack').read_bytes())
    digest = lambda: hashlib.sha256(serialization.to_bytes(state)).hexdigest()
    initial_hash = digest()
    out = a.output.resolve()
    out.mkdir(parents=True)
    write_json(out/'plan.json', dict(manifest=plan['manifest'], configuration=plan['configuration_path'],
                                   source_run=str(run), config=config))
    report = dict(scope='FIVE_BEHAVIOR_POLICY_COMPARISON', status='RUNNING', arm=a.arm,
        versions=versions, seed=config['seed'], deterministic=True, split='validation',
        training_updates=0, replay_insertions=0, qualified=False, checkpoint=str(checkpoint) if checkpoint else None,
        model_updates=int(state.updates) if a.arm != 'rule-reference' else None,
        command_supplier=source_eval['command_supplier'], selected_conditions=selected,
        expected_episodes=len(selected), episodes=[], state_sha256_before=initial_hash,
        script_sha256=file_hash(__file__), rule_definition='Existing command reference and fan7 with raw_u=0; NOT FrenetTeacher')
    report['residual_speed_trial'] = bool(a.residual_speed_trial)
    report['current_lane_bounds_trial'] = bool(a.current_lane_bounds_trial)
    if a.current_lane_bounds_trial:
        report['current_lane_bounds_trial_sha256'] = file_hash(ROOT/'src/autonav/evaluation/sac/keep_progress_trial.py')
    if a.residual_speed_trial:
        report['residual_speed_trial_source'] = 'src/autonav/planning/references/sac_residual_speed.py'
        report['residual_speed_trial_sha256'] = file_hash(ROOT/report['residual_speed_trial_source'])
    started = time.monotonic()
    write_json(out/'report.json', report)
    try:
        with (out/'ticks.jsonl').open('x') as ticks, (out/'decisions.jsonl').open('x') as decisions, (out/'episodes.jsonl').open('x') as eps, (out/'context.jsonl').open('x') as ctx:
            for key in selected:
                row = pool[key]
                e = FiveBehaviorEnvironment(ROOT/config['environment_configuration'])
                b = reset_selected(e, row, config['seed'])
                policy = Policy(state.actor, config['seed'], deterministic=True)
                selector = command_selector(read_json(ROOT/config['selector_configuration']))
                if a.current_lane_bounds_trial:
                    from autonav.evaluation.sac.keep_progress_trial import install_current_lane_bounds
                    selector.restart = install_current_lane_bounds(selector.restart)
                if a.residual_speed_trial:
                    from autonav.planning.references.sac_residual_speed import ResidualSpeedBudget
                    selector.restart = ResidualSpeedBudget(selector.restart)
                supplier = evaluation_supplier(Maneuver(row['mode']))
                metrics = EpisodeMetrics(row, e, ticks)
                while not (b.terminated or b.truncated):
                    json_line(ctx, drive_context(e, row))
                    old, previous, route = e.ego, e.ego_at(e.frame-1), e.route
                    s = project(route.center, old.position)[0]
                    if b.needs_sac_action:
                        raw = np.zeros((30, 2)) if a.arm == 'rule-reference' else policy.action(b.sac_observation)
                        original = proposal_from_action(e, b.token, raw, version=a.arm)
                        submitted, selection = selector.select(e, b.token, original)
                        result, b = e.step_waypoints(submitted, b.token)
                        item = SimpleNamespace(policy_proposal=original, submitted_proposal=submitted,
                                               selection=selection, transition=None)
                        metrics.decision(item)
                        log_decision(decisions, item, row, None)
                    else:
                        result, b = e.step_forced(b.token)
                    metrics.observe(e, result, reward_for_tick(e, result, old, previous, route, s))
                    if b.needs_ppo_action and not (b.terminated or b.truncated):
                        b = supplier(e, b)
                    if e.tick % 40 == 0:
                        print(a.arm, len(report['episodes'])+1, '/', len(selected), key, 'tick', e.tick, flush=True)
                episode = metrics.finish(e)
                report['episodes'].append(episode)
                json_line(eps, episode)
                write_json(out/'report.json', report)
                print(a.arm, key, episode['terminal_reason'], 'reject', episode['rejected_proposals'], flush=True)
        assert digest() == initial_hash
        report.update(status='COMPLETE', state_sha256_after=digest())
    except BaseException as exc:
        report.update(status='FAILED', error=str(exc))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        write_json(out/'report.json', report)


if __name__ == '__main__':
    main()
