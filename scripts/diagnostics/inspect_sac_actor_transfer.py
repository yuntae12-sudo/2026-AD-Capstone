#!/usr/bin/env python3
"""Check actor-only transfer on fixed native starts; no training or driving rollout."""
from autonav.paths import repository_root
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=repository_root()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configuration',type=Path,default=ROOT/'configs/experiments/sac_five_behavior_actor_transfer_v1.json')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline-checkpoint',type=Path)
    p.add_argument('--samples',type=int,default=2)
    a=p.parse_args()
    if not 0<=a.samples<=8:p.error('--samples must be 0..8')
    if a.output.exists():p.error('use a new output folder')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3');os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    import numpy as np
    from flax import serialization
    from autonav.contracts.observation import CoreObservation
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.planning.fan.configuration import command_selector as HybridFanSelector
    from autonav.training.sac.preflight import prepare
    from autonav.io import read_json, write_json
    from autonav.scenarios.five_behavior_manifest import reset_selected
    from autonav.training.sac.five_behavior_data import MODES
    from autonav.training.sac.five_behavior_initialization import initialize_joint, TRANSFER
    from autonav.training.sac.learner import initialize
    from autonav.planning.sac.policy import Policy, tensor_observation, proposal_from_action
    config,scenes,versions,_=prepare(a.configuration,a.manifest)
    if config['initialization']!=TRANSFER:raise ValueError('requires explicit actor-only transfer configuration')
    state=initialize_joint(config)
    source=versions['initialization']
    saved=serialization.msgpack_restore((Path(source['source'])/'online-learner.msgpack').read_bytes())
    expected=jax.tree_util.tree_leaves(saved['actor']['params'])
    actual=jax.tree_util.tree_leaves(state.actor.params)
    assert len(expected)==len(actual) and all(np.array_equal(x,y) for x,y in zip(expected,actual))
    template=initialize_joint(config,restore_template=True)
    for name in ('q1','q2','target1','target2','log_alpha','alpha_optimizer','rng'):
        assert serialization.to_bytes(getattr(template,name))==serialization.to_bytes(getattr(state,name)),name
    assert int(state.actor.step)==0 and int(state.updates)==0 and int(state.bc_updates)==0
    restored=serialization.from_bytes(template,serialization.to_bytes(state))
    # Mapping insertion order may change the encoded bytes after Flax restore.
    # Verify the structure, leaf dtypes and exact values instead.
    left, tree = jax.tree_util.tree_flatten(serialization.to_state_dict(state))
    right, restored_tree = jax.tree_util.tree_flatten(serialization.to_state_dict(restored))
    assert tree == restored_tree
    assert all(np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x,y)
               for x,y in zip(left,right))
    models=[('transfer_actor10000',state.actor)]
    baseline_sha=None
    if a.baseline_checkpoint:
        path=a.baseline_checkpoint;meta=read_json(path/'manifest.json');raw=(path/'learner.msgpack').read_bytes()
        baseline_sha=hashlib.sha256(raw).hexdigest()
        if baseline_sha!=meta['hashes']['learner.msgpack']:raise ValueError('baseline checkpoint checksum mismatch')
        for name in ('src/autonav/planning/sac/networks.py','src/autonav/planning/sac/policy.py','src/autonav/training/sac/replay.py','src/autonav/contracts/planning.py','src/autonav/environment/five_behavior/observation.py'):
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=meta['versions']['source_sha256'][name]:
                raise ValueError('baseline inference source changed: '+name)
        # This is fixed-input actor inference, not an old checkpoint resume or
        # evaluation. Runtime version guards are not bypassed in those entrypoints.
        base=initialize(tensor_observation(CoreObservation.empty()),config['seed'])
        params=serialization.from_state_dict(base.actor.params,serialization.msgpack_restore(raw)['actor']['params'])
        models.append(('joint1000_recorded_baseline',base.actor.replace(params=jax.device_put(params))))
    a.output.mkdir(parents=True)
    report=dict(status='RUNNING',scope='ACTOR_TRANSFER_FIXED_INPUT_DIAGNOSTIC_NOT_ROLLOUT',
        qualified=False,seed=config['seed'],configuration=str(a.configuration.resolve()),
        manifest=str(a.manifest.resolve()),versions=versions,source=source,baseline_sha256=baseline_sha,
        structural_compatibility=True,actor_weights_exact=True,fresh_critics_optimizer_alpha=True,
        serialization_roundtrip=True,training_updates=0,bc_updates=0,replay_insertions=0,environment_steps=0,
        samples_per_state=a.samples,rows=[],limitations=['Tensor shape compatibility is not command-semantic or driving qualification.',
        'Mean/samples on selected TRAIN initial states only; no validation or independent test.',
        'Safety checker includes virtual PD prediction, not an executed simulator rollout.'])
    write_json(a.output/'report.json',report)
    try:
        for mode in MODES:
            row=scenes.for_mode('train',mode)[0]
            e=FiveBehaviorEnvironment(ROOT/config['environment_configuration']);boundary=reset_selected(e,row,config['seed'])
            heading=np.array([np.cos(e.ego.yaw),np.sin(e.ego.yaw)])
            for name,actor in models:
                for deterministic in (True,False):
                    policy=Policy(actor,config['seed'],deterministic)
                    for sample in range(1 if deterministic else a.samples):
                        raw=policy.action(boundary.sac_observation)
                        proposal=proposal_from_action(e,boundary.token,raw)
                        selector=HybridFanSelector(read_json(ROOT/config['selector_configuration']))
                        submitted,selection=selector.select(e,boundary.token,proposal)
                        report['rows'].append(dict(model=name,mode=mode,scene_id=row['scene_id'],start_frame=row['start_frame'],split=row['split'],raw_sha256=row['raw_sha256'],
                            kind='mean' if deterministic else 'sample',sample=sample,raw_abs_max=float(np.max(np.abs(raw))),
                            rear_distance_m=max(0.,float(-np.min((proposal.xy_world-e.ego.position)@heading))),
                            selected_offset_m=selection['selected_offset_m'],accepted=selection['selected_offset_m'] is not None,
                            reasons=[c['reason'] for c in selection['checks']],center_reference=selection['center_reference'],
                            checks=selection['checks'],
                            original_xy=proposal.xy_world.tolist(),submitted_xy=submitted.xy_world.tolist()))
                        assert e.tick==0
                print(mode,name,'checked',flush=True)
            write_json(a.output/'report.json',report)
        report['status']='COMPLETE'
        report['mean_acceptance']={name:{m:next(r['accepted'] for r in report['rows'] if r['model']==name and r['mode']==m and r['kind']=='mean') for m in MODES} for name,_ in models}
    except BaseException as exc:
        report.update(status='FAILED',error=str(exc));raise
    finally:write_json(a.output/'report.json',report)
    print(json.dumps(report['mean_acceptance'],ensure_ascii=False),flush=True)
    print('COMPLETE: structural transfer verified; no driving-performance qualification. '+str(a.output/'report.json'))


if __name__=='__main__':main()
