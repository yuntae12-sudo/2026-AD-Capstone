"""User-started PPO updates against an immutable SAC/selector execution path."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import os
import time
import numpy as np

from autonav.io import read_json, write_json, json_line
from autonav.paths import repository_root


def run(plan, output, *, collect_only=0):
    """Collect-only measures throughput without updates; never means training success."""
    import jax
    import jax.numpy as jnp
    from flax import serialization
    from autonav.decision.ppo.policy import FiveBehaviorPolicy
    from autonav.decision.ppo.networks import stack_observations
    from autonav.planning.sac.inference_checkpoint import load_policy
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.evaluation.ppo_sac import execution_selector
    from autonav.training.ppo.learner import create_state, initialize_from_policy, masked_log_probs, update, Hyperparameters
    from autonav.training.ppo.returns import decision_gae
    from autonav.training.ppo.rollout import collect_decision
    from autonav.training.ppo.checkpoint import save
    from autonav.safety.trajectory import sweep_resolution_trial
    from autonav.planning.references.sac_footprint_refinement import footprint_refinement_trial
    from autonav.integration.ppo_sac import ACTION_NAMES

    if type(collect_only) is not int or collect_only<0:
        raise ValueError('collect-only budget must be nonnegative')
    root=repository_root();output=Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for path, expected in plan['input_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('prepared input changed: '+path)
    for path,expected in plan.get('source_sha256',{}).items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:
            raise ValueError('prepared source changed: '+path)
    output.mkdir(parents=True)
    write_json(output/'plan.json',plan)
    config=plan['configuration'];execution=plan['execution_configuration']
    hp=Hyperparameters(**plan['hyperparameters'])
    report=dict(plan,status='RUNNING',pid=os.getpid(),
        process_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ',1)[1].split()[19],
        started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        collect_only_decisions=collect_only,episodes=[],updates=[],current_episode=None,
        platform=jax.default_backend(),latest_checkpoint=None,
        action_coverage={name:dict(available=0,selected=0) for name in ACTION_NAMES},
        completed_commands={},experimental_training=config.get('experimental_training'),
        minimum_sweep_interval_s=config.get('minimum_sweep_interval_s',.002),
        footprint_refinement_trial=config.get('footprint_refinement_trial',False),refinement_attempts=0)
    write_json(output/'report.json',report)
    clock=time.monotonic();state=None;frozen_actor_hash=None
    key=jax.random.PRNGKey(plan['seed']);rng=np.random.default_rng(plan['seed'])
    scenario_rng=np.random.default_rng(plan['seed']);episode_index=0
    e=boundary=selector=None;batch=[];episode_return=0.
    by_scene={scene:[r for r in plan['rows'] if r['raw_sha256']==scene]
              for scene in sorted({r['raw_sha256'] for r in plan['rows']})}
    scene_keys=list(by_scene)

    def tick_progress(env, step, reward, trace):
        nonlocal episode_return
        report['physical_ticks']+=1;episode_return+=reward.training
        report['refinement_attempts']=len(refinements)
        report['current_episode']=dict(scene_id=row['scene_id'],start_frame=row['start_frame'],
            episode_index=episode_index-1,ticks=env.tick,return_training=episode_return)
        from autonav.environment.five_behavior.reactive_rear import snapshot
        traffic=dict(traffic=env.traffic_experiment,traffic_state=snapshot(env)) if config.get('experimental_training') else {}
        completion=bool(env.completion_event)
        if completion:
            name=trace['command'];report['completed_commands'][name]=report['completed_commands'].get(name,0)+1
        json_line(ticks,dict(scene_id=row['scene_id'],start_frame=row['start_frame'],
            case_id=f'episode-{episode_index-1}',episode_index=episode_index-1,
            completion_event=completion,**traffic,**trace))
        report['elapsed_s']=time.monotonic()-clock
        report['physical_ticks_per_second']=report['physical_ticks']/max(report['elapsed_s'],1e-9)
        write_json(output/'report.json',report)

    @jax.jit
    def forward(params, inputs):
        return state.apply_fn({'params':params},inputs)

    try:
        initial_policy=FiveBehaviorPolicy(plan['ppo_checkpoint'],specification=root/execution['ppo_specification'])
        sac=load_policy(plan['sac_checkpoint'],root/execution['sac_migration'],seed=plan['seed'],deterministic=True)
        frozen_actor_hash=hashlib.sha256(serialization.to_bytes(sac.actor.params)).hexdigest()
        report['frozen_sac_actor_sha256']=frozen_actor_hash
        with footprint_refinement_trial(report['footprint_refinement_trial']) as refinements, sweep_resolution_trial(report['minimum_sweep_interval_s']), (output/'ticks.jsonl').open('x') as ticks, (output/'decisions.jsonl').open('x') as decisions:
            while report['training_updates']<config['updates']:
                if collect_only and report['decisions']>=collect_only:
                    break
                if boundary is None or boundary.terminated or boundary.truncated:
                    group=by_scene[scene_keys[int(scenario_rng.integers(len(scene_keys)))]]
                    row=group[int(scenario_rng.integers(len(group)))]
                    raw=Path(row['proto_path']).read_bytes()
                    if hashlib.sha256(raw).hexdigest()!=row['raw_sha256']:
                        raise ValueError('raw scene changed after preflight')
                    scenario=parse_scenario(raw)
                    if scenario.scenario_id!=row['scene_id']:
                        raise ValueError('scene identity mismatch')
                    e=FiveBehaviorEnvironment(root/execution['environment_configuration'])
                    boundary=e.reset(at_frame(scenario,row['start_frame']),seed=plan['seed']+episode_index)
                    if e.start_frame!=row['start_frame'] or not boundary.needs_ppo_action:
                        raise ValueError('native reset did not yield the requested PPO boundary')
                    selector=execution_selector(read_json(root/execution['selector_configuration']),
                        current_lane_bounds_trial=config['current_lane_bounds_trial'])
                    episode_index+=1;episode_return=0.
                observation=boundary.ppo_observation
                inputs=stack_observations([observation])
                if state is None:
                    initial_policy.evaluate(observation)  # validate original parameter shape/dtype
                    fresh=create_state(jax.random.PRNGKey(plan['seed']),inputs,hp)
                    state=initialize_from_policy(fresh,initial_policy._parameters,
                        reset_value=config.get('initialization')=='actor_shared_reset_value')
                    initial_logits,_=state.apply_fn({'params':initial_policy._parameters},inputs)
                    transferred_logits,_=state.apply_fn({'params':state.params},inputs)
                    if not np.array_equal(np.asarray(initial_logits),np.asarray(transferred_logits)):
                        raise ValueError('PPO actor outputs changed during initialization')
                    report['initial_actor_logits_unchanged']=True
                    report['optimizer_initial_step']=int(state.step)
                    report['initial_ppo_parameter_sha256']=hashlib.sha256(serialization.to_bytes(state.params)).hexdigest()
                logits,values=forward(state.params,inputs)
                log_probs=masked_log_probs(logits,inputs['action_mask'])
                key,sample_key=jax.random.split(key)
                action=int(jax.random.categorical(sample_key,log_probs[0]))
                logp=float(log_probs[0,action]);value=float(values[0])
                if not np.isfinite(logp) or not np.isfinite(value):
                    raise FloatingPointError('nonfinite sampled PPO value/probability')
                start=e.tick
                transition=collect_decision(e,boundary,action,observation.candidate_tokens[action],
                    sac.propose,selector,gamma=plan['gamma'],tick_observer=tick_progress)
                boundary=transition.boundary
                next_value=0.
                if transition.bootstrap:
                    _,v=forward(state.params,stack_observations([boundary.ppo_observation]));next_value=float(v[0])
                batch.append((observation,action,logp,value,transition.reward,next_value,
                              transition.discount,transition.bootstrap,transition.episode_end))
                report['decisions']+=1
                for i,name in enumerate(ACTION_NAMES):
                    report['action_coverage'][name]['available']+=int(observation.action_mask[i])
                    report['action_coverage'][name]['selected']+=int(action==i)
                json_line(decisions,dict(episode_index=episode_index-1,scene_id=row['scene_id'],
                    start_frame=row['start_frame'],start_tick=start,action=action,
                    action_mask=np.asarray(inputs['action_mask'][0],bool).tolist(),
                    logits=np.asarray(logits[0]).tolist(),
                    action_probabilities=np.asarray(jnp.exp(log_probs[0])).tolist(),
                    policy_update=report['training_updates'],
                    behavior_log_prob=logp,value=value,
                    reward=transition.reward,next_value=next_value,discount=transition.discount,
                    delta_ticks=transition.delta_ticks,bootstrap=transition.bootstrap,episode_end=transition.episode_end))
                if transition.episode_end:
                    report['episodes'].append(dict(scene_id=row['scene_id'],start_frame=row['start_frame'],
                        episode_index=episode_index-1,ticks=e.tick,return_training=episode_return,
                        outcome=boundary.terminal_reason.value,episode_finished=True))
                    report['current_episode']=None
                if not collect_only and len(batch)==config['rollout_decisions']:
                    obs,actions,logps,values,rewards,next_values,discounts,bootstrap,ends=zip(*batch)
                    advantages,returns=decision_gae(rewards,values,next_values,discounts,bootstrap,ends,plan['gae_lambda'])
                    data=dict(observations=stack_observations(obs),actions=np.asarray(actions,np.int32),
                        old_logp=np.asarray(logps,np.float32),advantages=advantages,returns=returns)
                    state,metrics=update(state,data,rng,hp)
                    report['training_updates']+=1
                    report['updates'].append(dict(update=report['training_updates'],**metrics))
                    checkpoint=output/'checkpoints'/f"update-{report['training_updates']:06d}"
                    save(checkpoint,state,key,dict(frozen_sac_learner_sha256=read_json(root/execution['sac_migration'])['learner_sha256'],
                        optimizer_rng=rng.bit_generator.state,scenario_rng=scenario_rng.bit_generator.state,
                        episode_index=episode_index,training_updates=report['training_updates'],
                        hyperparameters=asdict(hp),configuration=config,execution_configuration=execution,
                        input_sha256=plan['input_sha256'],source_sha256=plan['source_sha256'],
                        code_head=plan['code_head'],code_uncommitted=plan['code_uncommitted']))
                    report['latest_checkpoint']=str(checkpoint.resolve())
                    evaluation=dict(execution,ppo_checkpoint=str(checkpoint.resolve()),
                        current_lane_bounds_trial=config['current_lane_bounds_trial'],
                        minimum_sweep_interval_s=report['minimum_sweep_interval_s'],
                        footprint_refinement_trial=report['footprint_refinement_trial'],
                        ppo_specification=str((checkpoint/'model_identity.json').resolve()))
                    write_json(checkpoint/'evaluation.json',evaluation)
                    batch.clear()
                write_json(output/'report.json',report)
        report['status']='COLLECTION_BUDGET_COMPLETE' if collect_only else 'TRAINING_BUDGET_COMPLETE'
        report['untrained_decisions']=len(batch)
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=repr(exc),
                      discarded_rollout_decisions=len(batch))
        raise
    finally:
        if 'refinements' in locals() and report['footprint_refinement_trial']:
            write_json(output/'refinements.json',refinements)
        report['final_ppo_parameter_sha256']=(hashlib.sha256(serialization.to_bytes(state.params)).hexdigest()
                                             if state is not None else None)
        report['elapsed_s']=time.monotonic()-clock
        report['finished_at']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        report['inputs_unchanged']=all(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
                                       for p,h in plan['input_sha256'].items())
        report['sources_unchanged']=all((root/p).is_file() and hashlib.sha256((root/p).read_bytes()).hexdigest()==h
                                      for p,h in plan.get('source_sha256',{}).items())
        report['sac_parameters_unchanged']=(frozen_actor_hash is not None and
            hashlib.sha256(serialization.to_bytes(sac.actor.params)).hexdigest()==frozen_actor_hash)
        if not report['inputs_unchanged'] or not report['sources_unchanged'] or (frozen_actor_hash is not None and not report['sac_parameters_unchanged']):
            report.update(status='FAILED',error='frozen inputs/SAC changed during run')
        write_json(output/'report.json',report)
    if report['status']=='FAILED':
        raise ValueError(report['error'])
    return report
