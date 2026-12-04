#!/usr/bin/env python3
"""Fixed-weight, bounded physical rollout. No optimizer, replay or training updates."""
from autonav.paths import repository_root
import argparse
import os
from pathlib import Path
import sys
ROOT=repository_root()

def append_stop_restart(events, tick, speed, threshold):
    """Record one restart for each released STOP, not just one per episode."""
    if speed <= threshold:
        return False
    for event in reversed(events):
        if event['phase'] == 'RESTARTED':
            return False
        if event['phase'] == 'RELEASED':
            events.append(dict(phase='RESTARTED',tick=tick,speed_mps=speed,
                               command_id=event['command_id']))
            return True
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configuration',type=Path,default=ROOT/'configs/experiments/sac_five_behavior_actor_transfer_v1.json')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ticks',type=int,default=100)
    p.add_argument('--split',choices=['train','validation'],default='train')
    p.add_argument('--stochastic',action='store_true')
    p.add_argument('--policy-kind',choices=['sac','rule-reference'],default='sac',
                   help='Rule reference uses zero SAC residual with the same 7-candidate adapter/checker/PD; no actor output.')
    p.add_argument('--checkpoint',type=Path,help='Fixed native joint learner for inference under the explicit diagnostic configuration; never resume training/replay.')
    p.add_argument('--context-trace',action='store_true',help='Record current objects, PD memory and command causes for failure replay.')
    p.add_argument('--supplier',choices=['native','moving-lead-follow'],default='native',
                   help='Optional command-selection ablation; never a default PPO replacement.')
    p.add_argument('--modes',nargs='+',choices=['KEEP','FOLLOW','MERGE','AVOID','STOP'],
                   help='Bounded diagnostic subset. A subset cannot qualify all five modes.')
    p.add_argument('--conditions',nargs='+',help='Exact scene_id:start_frame:MODE keys from this manifest.')
    a=p.parse_args()
    if not 1<=a.ticks<=200:p.error('--ticks must be 1..200')
    if a.policy_kind=='rule-reference' and a.stochastic:p.error('rule reference has no stochastic actor')
    if a.output.exists():p.error('use a new output directory')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true';os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import time,json,hashlib,signal
    def interrupted(signum,frame):
        raise InterruptedError(f'received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    from types import SimpleNamespace
    import numpy as np
    from flax import serialization
    from autonav.contracts.planning import Maneuver
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.road_geometry import project
    from autonav.training.sac.preflight import prepare
    from autonav.evaluation.sac.metrics import EpisodeMetrics, log_decision
    from autonav.evaluation.sac.five_behavior import evaluation_supplier
    from autonav.io import json_line
    from autonav.scenarios.five_behavior_manifest import reset_selected
    from autonav.io import read_json, write_json
    from autonav.training.sac.five_behavior_data import MODES
    from autonav.training.sac.five_behavior_initialization import initialize_joint
    from autonav.planning.sac.policy import Policy, proposal_from_action
    from autonav.training.sac.five_behavior import reward_for_tick
    from autonav.planning.fan.configuration import command_selector as HybridFanSelector
    from contextlib import nullcontext
    from autonav.evaluation.sac.drive_context import drive_context
    from autonav.environment.five_behavior.reactive_rear import snapshot as traffic_snapshot
    config,scenes,versions,_=prepare(a.configuration,a.manifest)
    state=initialize_joint(config)
    checkpoint_evidence=None
    if a.checkpoint:
        from autonav.provenance import file_hash
        checkpoint=a.checkpoint.resolve()
        meta=read_json(checkpoint/'manifest.json')
        for key in ('initialization','observation_semantics','action_semantics'):
            if meta['versions'][key] != versions[key]:
                raise ValueError('checkpoint model/schema mismatch: '+key)
        learner=checkpoint/'learner.msgpack'
        if file_hash(learner)!=meta['hashes']['learner.msgpack']:
            raise ValueError('checkpoint checksum mismatch')
        state=serialization.from_bytes(state,learner.read_bytes())
        if int(state.bc_updates)!=0:raise ValueError('BC checkpoint is not allowed')
        checkpoint_evidence=dict(path=str(checkpoint),learner_sha256=file_hash(learner),
            source_versions=meta['versions'],evaluation_versions=versions,
            mode='FIXED_MODEL_NEW_CONFIGURATION_NOT_RESUME',model_updates=int(state.updates))
    model_updates=int(state.updates)
    initial_hash=hashlib.sha256(serialization.to_bytes(state)).hexdigest()
    requested=[m for m in MODES if a.modes is None or m in a.modes]
    chosen=[scenes.for_mode(a.split,m)[0] for m in requested if scenes.for_mode(a.split,m)]
    if a.conditions:
        if len(set(a.conditions))!=len(a.conditions):p.error('duplicate condition')
        pool={f"{r['scene_id']}:{r['start_frame']}:{r['mode']}":r for r in scenes.rows
              if r['split']==a.split and r['mode'] in requested}
        if any(k not in pool for k in a.conditions):p.error('condition not found in selected split/modes')
        chosen=[pool[k] for k in a.conditions]
        requested=[m for m in requested if any(r['mode']==m for r in chosen)]
    out=a.output.resolve();out.mkdir(parents=True)
    write_json(out/'plan.json',dict(configuration=str(a.configuration.resolve()),manifest=str(a.manifest.resolve()),versions=versions,config=config))
    report=dict(status='RUNNING',scope='SHORT_DRIVE_DIAGNOSTIC',qualified=False,training_ready=False,
        updates=0,training_updates=0,replay_insertions=0,split=a.split,seed=config['seed'],
        deterministic=not a.stochastic,versions=versions,initialization=versions['initialization'],
        policy_kind=a.policy_kind,
        traffic_semantics=read_json(ROOT/config['environment_configuration']).get('experimental_traffic',{'model':'log_replay'}),
        task_semantics=dict(avoid_completion=read_json(ROOT/config['environment_configuration']).get('avoid_completion','passed_target_v1')),
        inference_checkpoint=checkpoint_evidence,model_updates=model_updates,
        tick_limit=a.ticks,expected_episodes=len(chosen),requested_modes=requested,
        selected_conditions=[f"{r['scene_id']}:{r['start_frame']}:{r['mode']}" for r in chosen],
        episodes=[],missing_modes=[m for m in requested if not scenes.for_mode(a.split,m)],
        criteria='No collision/offroad/invalid data; no all-fan failure or emergency; lateral task/STOP completion required. A horizon censor is not success.',
        state_sha256_before=initial_hash,
        diagnostic_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        context_trace=bool(a.context_trace),
        context_trace_sha256=hashlib.sha256((ROOT/'src/autonav/evaluation/sac/drive_context.py').read_bytes()).hexdigest() if a.context_trace else None,
        command_supplier=('native_stop_priority_then_task_or_follow_keep_v1' if a.supplier=='native'
                          else 'moving_lead_follow_ablation_v2'),
        note='Selected native starts, fixed weights, bounded physical rollout; no learning and no independent test.')
    start=time.monotonic();write_json(out/'report.json',report)
    try:
        with (out/'ticks.jsonl').open('x') as ticks,(out/'decisions.jsonl').open('x') as decisions,(out/'episodes.jsonl').open('x') as eps, (out/'traffic.jsonl').open('x') as traffic_file, ((out/'context.jsonl').open('x') if a.context_trace else nullcontext()) as context:
            for row in chosen:
                e=FiveBehaviorEnvironment(ROOT/config['environment_configuration']);b=reset_selected(e,row,config['seed'])
                policy=Policy(state.actor,config['seed'],deterministic=not a.stochastic)
                selector=HybridFanSelector(read_json(ROOT/config['selector_configuration']))
                if a.supplier=='moving-lead-follow':
                    from autonav.training.sac.diagnostic_supplier import moving_lead_follow_supplier
                    supplier=moving_lead_follow_supplier(Maneuver(row['mode']))
                else:supplier=evaluation_supplier(Maneuver(row['mode']))
                metrics=EpisodeMetrics(row,e,ticks)
                traffic_trace=[]
                if e.traffic_experiment:
                    traffic_trace.append(traffic_snapshot(e))
                    json_line(traffic_file,dict(scene_id=row['scene_id'],start_frame=row['start_frame'],**traffic_trace[-1]))
                stopped=0;rear=0.;first_rejection=None;first_emergency=None;stop_events=[];stop_phases=set()
                initial_position=e.ego.position.copy()
                while not(b.terminated or b.truncated) and e.tick<a.ticks:
                    if context is not None:json_line(context,drive_context(e,row))
                    old=e.ego;previous=e.ego_at(e.frame-1);route=e.route;s=project(route.center,old.position)[0]
                    collected=None
                    if b.needs_sac_action:
                        action=policy.action(b.sac_observation) if a.policy_kind=='sac' else np.zeros((30,2))
                        original=proposal_from_action(e,b.token,action)
                        forward=np.array([np.cos(e.ego.yaw),np.sin(e.ego.yaw)])
                        rear=max(rear,float(max(0,-np.min((original.xy_world-e.ego.position)@forward))))
                        submitted,selection=selector.select(e,b.token,original)
                        result,b=e.step_waypoints(submitted,b.token)
                        collected=SimpleNamespace(policy_proposal=original,submitted_proposal=submitted,selection=selection,transition=None)
                        metrics.decision(collected);log_decision(decisions,collected,row,None)
                    else:result,b=e.step_forced(b.token)
                    reward=reward_for_tick(e,result,old,previous,route,s);metrics.observe(e,result,reward)
                    if e.traffic_experiment:
                        traffic_trace.append(traffic_snapshot(e))
                        json_line(traffic_file,dict(scene_id=row['scene_id'],start_frame=row['start_frame'],**traffic_trace[-1]))
                    executed=result.executed_command_snapshot
                    if executed.draft.maneuver==Maneuver.STOP:
                        distance=float(np.linalg.norm(e.ego.position-executed.draft.target_pose_world[:2]))
                        phase=('RELEASED' if e.command.draft.maneuver!=Maneuver.STOP else
                               'HOLD' if e.feedback.stage.value=='HOLD' else
                               'AT_GOAL_STOPPED' if distance<=e.settings['stop_position_tolerance_m'] and e.ego.speed<=e.settings['stop_speed_tolerance_mps'] else None)
                        key=(executed.command_id,phase)
                        if phase and key not in stop_phases:
                            stop_phases.add(key);stop_events.append(dict(phase=phase,tick=e.tick,command_id=executed.command_id,
                                goal_distance_m=distance,speed_mps=e.ego.speed,remaining_reasons=sorted(e.stop_reasons)))
                    else:
                        append_stop_restart(stop_events,e.tick,e.ego.speed,
                                            e.settings['stop_speed_tolerance_mps'])
                    stopped+=int(e.ego.speed<.1)
                    if not result.check_result.valid and first_rejection is None:
                        first_rejection=dict(tick=result.pre_token.sim_tick,reason=result.check_result.reason)
                    if result.source.value=='EMERGENCY' and first_emergency is None:first_emergency=result.pre_token.sim_tick
                    if b.needs_ppo_action and not(b.terminated or b.truncated):b=supplier(e,b)
                    if e.tick%20==0:
                        report['current']=dict(mode=row['mode'],tick=e.tick,cap=a.ticks)
                        report['elapsed_seconds']=time.monotonic()-start;write_json(out/'report.json',report)
                        print(f"{len(report['episodes'])+1}/{len(chosen)} {row['mode']} tick {e.tick}/{a.ticks}",flush=True)
                item=metrics.finish(e);item.update(horizon_censored=not(b.terminated or b.truncated),stopped_ticks=stopped,
                    max_raw_rear_m=rear,first_rejection=first_rejection,first_emergency_tick=first_emergency,
                    displacement_m=float(np.linalg.norm(e.ego.position-initial_position)),split=a.split)
                item['stop_lifecycle_events']=stop_events
                item['stop_lifecycle_schema']='per_stop_command_v2'
                if e.traffic_experiment:
                    item['traffic_experiment']=e.traffic_experiment
                    item['traffic_trace']=traffic_trace
                    item['traffic_validation']='DIAGNOSTIC_ONLY_NOT_GENERAL_TRAFFIC_VALIDATION'
                physical_ok=(item['terminal_reason'] not in ('COLLISION','OFFROAD','TASK_LOST') and item['invalid_ticks']==0
                    and item['all_fan_failed_decisions']==0 and item['sources'].get('EMERGENCY',0)==0)
                task_ok=(item['completed_commands'].get(row['mode'],0)>0 if row['mode'] in ('MERGE','AVOID','STOP')
                    else item['terminal_reason']=='ROUTE_GOAL')
                item['readiness_pass']=bool(physical_ok and task_ok)
                report['episodes'].append(item);json_line(eps,item);write_json(out/'report.json',report)
                print(row['mode'],item['terminal_reason'] or 'HORIZON_LIMIT',item['physical_ticks'],'ticks',item['all_fan_failed_decisions'],'all-fan failures',flush=True)
        report['status']='COMPLETE'
        report['state_sha256_after']=hashlib.sha256(serialization.to_bytes(state)).hexdigest()
        assert initial_hash==report['state_sha256_after'] and int(state.updates)==model_updates
        report['training_ready']=(report['traffic_semantics']['model'] in ('log_replay','bounded_command_rear_idm_v2') and a.supplier=='native' and len(chosen)==5
            and {r['mode'] for r in chosen}==set(MODES) and all(e['readiness_pass'] for e in report['episodes']))
        report['verdict']='SHORT_CHECK_PASS_NOT_GENERALIZATION' if report['training_ready'] else 'DO_NOT_START_TRAINING'
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'FAILED',
                      error=str(exc),training_ready=False);raise
    finally:
        report['elapsed_seconds']=time.monotonic()-start;write_json(out/'report.json',report)
    print(report['verdict'],str(out/'report.json'),flush=True)


if __name__=='__main__':main()
