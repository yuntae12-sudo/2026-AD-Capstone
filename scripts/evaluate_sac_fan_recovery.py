#!/usr/bin/env python3
"""Bounded hybrid fan rollout. No learner updates, replay insertion or adoption."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['JAX_PLATFORMS']='cpu'
os.environ['JAX_ENABLE_X64']='true'
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--configuration',type=Path,required=True)
    p.add_argument('--scene',required=True)
    p.add_argument('--provider',choices=['fixed_keep','fixed_follow'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-ticks',type=int,default=200)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.max_ticks < 1: p.error('--max-ticks must be positive')
    import numpy as np
    import jax
    from flax import serialization
    from src.training.sac.runtime import selected_scenes,write_report
    from src.training.sac.policy import tensor_observation,proposal_from_action
    from src.visualization.sac_rollout import capture
    from src.scenarios.womd20 import parse_scenario
    from scripts.sac_diagnostic_actor import diagnostic_actor
    from src.planning.sac_fan_selector import HybridFanSelector

    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    config=json.loads(args.configuration.read_text())
    offsets=config['lateral_offsets_m']
    if (config['total_candidates'] != len(offsets) or len(offsets) != 7
            or offsets != [0., -.2, .2, -.4, .4, -.6, .6]):
        raise ValueError('requires the configured center + three pairs of fan candidates')
    if (config.get('reward_ttc_threshold_s') != 3. or config.get('road_margin_m') != .1
            or config.get('collision_margin_m') != .3):
        raise ValueError('this diagnostic does not change reward or safety settings')
    source=json.loads((args.diagnostic/'report.json').read_text())
    arm=source['arms']['online'];weights=args.diagnostic/'online-learner.msgpack'
    if source['status'] != 'COMPLETE' or sha(weights) != arm['learner_sha256']:
        raise ValueError('incomplete or mismatched source model')
    state=serialization.msgpack_restore(weights.read_bytes())
    if state['bc_updates'] != 0: raise ValueError('requires a BC0 source model')
    actor=diagnostic_actor(arm,restoring=True)
    params=jax.tree_util.tree_map(jax.numpy.asarray,state['actor']['params'])
    forward=jax.jit(lambda obs:actor.apply({'params':params},obs)[0])
    rows=[(r,path) for r,path in selected_scenes(args.manifest,'validation')
          if (r['scene_id'],r['provider'])==(args.scene,args.provider)]
    if len(rows) != 1: raise ValueError('scene/provider absent or ambiguous')
    primary_checks=[]
    selector = HybridFanSelector(config)
    def propose(e,token):
        mu=forward(tensor_observation(e._boundary().sac_observation))
        raw=np.asarray(mu[0],np.float64)
        primary=proposal_from_action(e,token,raw)
        selected, detail = selector.select(e, token, primary)
        primary_checks.append(detail)
        return selected
    label = ('SAC + fan7 + kinematic restart (hybrid diagnostic)' if selector.restart is not None
             else 'SAC mean + fan7 (hybrid diagnostic)')
    report=dict(status='RUNNING',scope=config['scope'],qualified=False,
                model_sha256=sha(weights),source_versions=source['versions'],configuration=config,
                configuration_sha256=sha(args.configuration),script_sha256=sha(__file__),
                restart_source_sha256=sha(Path(__file__).resolve().parents[1]/'src/planning/sac_fan_restart.py'),
                fan_source_sha256=sha(Path(__file__).resolve().parents[1]/'src/planning/sac_fan.py'),
                selector_source_sha256=sha(Path(__file__).resolve().parents[1]/'src/planning/sac_fan_selector.py'),
                scene_id=args.scene,provider=args.provider,seed=source['seed'],
                learning_updates=0,replay_insertions=0,
                note='Fixed trained weights; optional explicit kinematic restart reference, then seven geometric candidates and nearest first valid. This is a hybrid diagnostic, not pure-SAC learning or deployment. Prechecks are repeated by the unchanged environment; latency is not optimized.')
    args.output.mkdir(parents=True);write_report(args.output/'report.json',report)
    try:
        episode=capture(parse_scenario(rows[0][1].read_bytes()),args.provider,propose,
                        label,source['seed'],args.max_ticks)
        report.update(status='COMPLETE',outcome=episode['outcome'],summary=episode['summary'],
                      center_rejected=sum(not x['checks'][0]['valid'] for x in primary_checks),
                      recovered_by_fan=sum(x['selected_offset_m'] not in (None,0) for x in primary_checks),
                      no_valid_fan=sum(x['selected_offset_m'] is None for x in primary_checks),
                      candidate_checks=sum(len(x['checks']) for x in primary_checks))
        report['restart_reference_steps']=sum(x['center_reference']['source']=='LOW_SPEED_FORWARD_REFERENCE' for x in primary_checks)
        write_report(args.output/'episode.json',episode)
        write_report(args.output/'candidate-checks.json',primary_checks)
    except BaseException as exc:
        report.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:write_report(args.output/'report.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
