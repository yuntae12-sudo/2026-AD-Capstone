"""Recorded training-action diagnostics, with explicit comparison overrides."""
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time
import numpy as np

from autonav.io import read_json,write_json,json_line
from autonav.paths import repository_root
from autonav.evaluation.asmc_pd import now,digest


def capture_state(e, selector, proposal, configuration):
    """Local trusted diagnostic state; compiled backend functions are rebuilt."""
    states=[];reference=selector.restart
    while reference is not None:
        child='reference' if hasattr(reference,'reference') else 'fallback' if hasattr(reference,'fallback') else None
        states.append((child,{k:v for k,v in vars(reference).items()
                             if k!=child and not callable(v)}))
        reference=getattr(reference,child) if child else None
    return dict(environment={k:v for k,v in vars(e).items()
        if k not in ('_offroad','_overlap','_datatypes','_jnp','_runtime','_step','_step_cache','_scenario')},
        references=states,proposal=proposal,configuration=configuration)


def restore_capture(path):
    """Restore static candidate checks from trusted local captures only.

    This is not simulation/training resume: a reset rebuilds backend functions,
    but does not reconstruct a previously activated reactive-traffic runtime.
    Never advance physics from the returned diagnostic state.
    """
    import pickle
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.evaluation.ppo_sac import execution_selector
    saved=pickle.loads(Path(path).read_bytes());config=saved['configuration']
    e=FiveBehaviorEnvironment(config['environment_configuration'])
    # Backend imports/compiled metrics are initialized lazily by reset.
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    e.reset(at_frame(parse_scenario(Path(config['proto_path']).read_bytes()),config['start_frame']),seed=config['seed'])
    e.__dict__.update(saved['environment'])
    selector=execution_selector(config['selector'],current_lane_bounds_trial=config['current_lane_bounds_trial'])
    reference=selector.restart
    for child,state in saved['references']:
        reference.__dict__.update(state)
        reference=getattr(reference,child) if child else None
    return e,selector,saved['proposal']


def replay(training,episode,output,*,minimum_sweep_interval_s=.002,refinement_module=None,footprint_refinement=False,capture_ticks=(),environment_configuration=None):
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.planning.sac.inference_checkpoint import load_policy
    from autonav.evaluation.ppo_sac import execution_selector
    from autonav.training.ppo.rollout import collect_decision
    from autonav.decision.ppo.policy import FiveBehaviorPolicy
    from autonav.safety.trajectory import sweep_resolution_trial
    from autonav.planning.references.sac_footprint_refinement import footprint_refinement_trial

    if refinement_module and footprint_refinement:raise ValueError('choose formal refinement or isolated module')

    root=repository_root();training=Path(training).resolve();output=Path(output).resolve()
    plan=read_json(training/'plan.json');old_report=read_json(training/'report.json')
    old=next(e for e in old_report['episodes'] if e['episode_index']==episode)
    row=next(r for r in plan['rows'] if r['scene_id']==old['scene_id'] and r['start_frame']==old['start_frame'])
    import json
    decisions=[v for line in (training/'decisions.jsonl').open() if (v:=json.loads(line))['episode_index']==episode]
    expected=[v for line in (training/'ticks.jsonl').open() if (v:=json.loads(line))['episode_index']==episode]
    if digest(row['proto_path'])!=row['raw_sha256']:raise ValueError('raw scenario changed')
    output.mkdir(parents=True,exist_ok=False)
    inputs=set((root/'src/autonav').rglob('*.py'))|set((root/'configs').rglob('*.json'))
    inputs.update(training.glob('*.json'));inputs.update(training.glob('*.jsonl'))
    inputs.add(Path(row['proto_path']))
    # Training budgets vary. Never assume every run produced update 000004.
    # Failed/collection-only runs retain their initial inference policy.
    checkpoint=Path(old_report.get('latest_checkpoint') or plan['ppo_checkpoint'])
    specification=(checkpoint/'model_identity.json' if old_report.get('latest_checkpoint')
                   else root/plan['execution_configuration']['ppo_specification'])
    inputs.add(specification)
    for directory in (Path(plan['sac_checkpoint']),checkpoint):
        inputs.update(p for p in directory.rglob('*') if p.is_file())
    environment_path=(Path(environment_configuration).resolve() if environment_configuration else
                      root/plan['execution_configuration']['environment_configuration'])
    inputs.add(environment_path)
    if refinement_module:inputs.update(Path(refinement_module).parent.glob('*.py'))
    inputs.add(root/'scripts/evaluation/replay_ppo_failure.py')
    hashes={str(p):digest(p) for p in sorted(inputs)}
    write_json(output/'execution-inputs.json',hashes)
    started=time.monotonic()
    report=dict(scope='RECORDED_TRAINING_FAILURE_DIAGNOSTIC',status='RUNNING',pid=os.getpid(),
        process_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ',1)[1].split()[19],
        started_at=now(),episode_index=episode,scene_id=row['scene_id'],start_frame=old['start_frame'],
        seed=plan['seed']+episode,physical_ticks=0,training_updates=0,forced_actions=True,
        independent_test=False,performance_qualified=False,candidate_adopted=False,
        minimum_sweep_interval_s=minimum_sweep_interval_s,refinement_module=str(refinement_module) if refinement_module else None,
        footprint_refinement_trial=bool(footprint_refinement),
        recorded_outcome=old['outcome'],recorded_ticks=old['ticks'],refinement_attempts=0,
        capture_ticks=list(capture_ticks),captured_ticks=[],
        environment_configuration=str(environment_path),
        experimental_traffic=read_json(environment_path).get('experimental_traffic'),
        traffic_actor_ids=[],
        generation_conflicts=0,first_generation_conflict=None,
        policy_after_recorded_prefix='trained_greedy' if old_report.get('latest_checkpoint') else 'initial_greedy',
        fallback_checkpoint=str(checkpoint),execution_inputs_sha256=digest(output/'execution-inputs.json'))
    def save():
        report.update(updated_at=now(),elapsed_s=round(time.monotonic()-started,3));write_json(output/'report.json',report)
    save();trace=[];audit=[]
    try:
        conf=plan['execution_configuration']
        env=FiveBehaviorEnvironment(environment_path)
        boundary=env.reset(at_frame(parse_scenario(Path(row['proto_path']).read_bytes()),old['start_frame']),seed=report['seed'])
        sac=load_policy(plan['sac_checkpoint'],root/conf['sac_migration'],seed=plan['seed'],deterministic=True)
        selector=execution_selector(read_json(root/conf['selector_configuration']),
            current_lane_bounds_trial=plan['configuration']['current_lane_bounds_trial'])
        if capture_ticks:
            import pickle
            select=selector.select
            capture_configuration=dict(environment_configuration=str(environment_path),
                selector=read_json(root/conf['selector_configuration']),proto_path=row['proto_path'],
                start_frame=old['start_frame'],seed=report['seed'],
                current_lane_bounds_trial=plan['configuration']['current_lane_bounds_trial'])
            def capture_select(e,token,proposal):
                if e.tick in capture_ticks:
                    path=output/f'capture-{e.tick:06d}.pkl'
                    path.write_bytes(pickle.dumps(capture_state(e,selector,proposal,capture_configuration)))
                selected,detail=select(e,token,proposal)
                if e.tick in capture_ticks:
                    write_json(output/f'capture-{e.tick:06d}.json',dict(
                        state_sha256=digest(path),selection=detail,selected_xy=selected.xy_world.tolist()))
                    report['captured_ticks'].append(e.tick)
                return selected,detail
            selector.select=capture_select
        if refinement_module:
            path=Path(refinement_module).resolve();sys.path.insert(0,str(path.parent))
            spec=importlib.util.spec_from_file_location('isolated_refinement',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.install(output/'refinements.json');audit=module.audit
        def plain(v):
            if isinstance(v,np.ndarray):return v.tolist()
            if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
            return v
        with footprint_refinement_trial(footprint_refinement) as formal_audit,sweep_resolution_trial(minimum_sweep_interval_s),(output/'ticks.jsonl').open('x') as ticks,(output/'details.jsonl').open('x') as details:
            if footprint_refinement:audit=formal_audit
            def observe(e,step,reward,entry):
                trace.append(entry);json_line(ticks,entry)
                reference=(step.selection or {}).get('center_reference',{})
                witnesses=[(reference.get(key) or {}).get('conflict_witness')
                    for key in ('current_lane_bounds','progress_envelope','keep_forecast_bounds')]
                witness=next((v for v in witnesses if v),None)
                if witness:
                    report['generation_conflicts']+=1
                    if report['first_generation_conflict'] is None:
                        report['first_generation_conflict']=dict(tick=e.tick,**witness)
                from autonav.environment.five_behavior.reactive_rear import snapshot
                traffic_state=snapshot(e)
                report['traffic_actor_ids']=list((getattr(e,'traffic_experiment',None) or {}).get(
                    'selected_actor_ids',[]))
                json_line(details,dict(tick=e.tick,ego=plain(asdict(e.ego)),speed=e.ego.speed,
                    check=asdict(step.result.check_result),contacts=getattr(e,'_actual_collision_contacts',[]),
                    traffic=getattr(e,'traffic_experiment',None),traffic_state=traffic_state,control=asdict(e.memory)))
                report.update(physical_ticks=e.tick,refinement_attempts=len(audit));save()
                if footprint_refinement:write_json(output/'refinements.json',audit)
            index=0;ppo=None;prefix=True;forced=[]
            while not(boundary.terminated or boundary.truncated):
                obs=boundary.ppo_observation
                if prefix and index<len(decisions) and env.tick==decisions[index]['start_tick'] and obs.action_mask[decisions[index]['action']]:
                    action=decisions[index]['action'];index+=1;forced.append(dict(tick=env.tick,action=action))
                else:
                    prefix=False
                    if ppo is None:ppo=FiveBehaviorPolicy(checkpoint,specification=specification)
                    action=ppo(obs)
                boundary=collect_decision(env,boundary,action,obs.candidate_tokens[action],sac.propose,selector,tick_observer=observe).boundary
        keys=set(expected[0])-{'episode_index','scene_id'}
        exact=len(trace)==len(expected) and all(all(t[k]==x[k] for k in keys) for t,x in zip(trace,expected))
        report.update(status='COMPLETE',outcome=boundary.terminal_reason.value if boundary.terminal_reason else None,
            exact_recorded_trace=exact,forced_decisions=forced,sources=dict(Counter(t['source'] for t in trace)),
            check_reasons=dict(Counter(t['check_reason'] for t in trace)))
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=repr(exc));raise
    finally:
        changed=[p for p,h in hashes.items() if not Path(p).is_file() or digest(p)!=h]
        report.update(inputs_unchanged=not changed,changed_inputs=changed,finished_at=now())
        if changed:report.update(status='FAILED',error='execution inputs changed during replay')
        save()
    return report
