#!/usr/bin/env python3
"""Bounded handoff wiring check with a scripted PPO stand-in, no learning."""
from autonav.paths import repository_root
import argparse
import os
from pathlib import Path
import sys

ROOT=repository_root()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configuration',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a fresh output directory')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    import jax
    import hashlib
    from flax import serialization
    from scripts.training.train_sac_five_behavior import resolve_checkpoint
    from autonav.contracts.planning import Maneuver, to_wire
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.integration.ppo_sac import ACTION_NAMES, PPOSACBridge
    from autonav.planning.references.sac_command_reference import command_selector
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.training.sac.five_behavior_runner import prepare, make_policy
    from autonav.training.sac.five_behavior_data import read_json, write_json
    from autonav.training.sac.five_behavior_initialization import initialize_joint
    c,scenes,versions,_=prepare(a.configuration,a.manifest)
    checkpoint=resolve_checkpoint(a.checkpoint);meta=read_json(checkpoint/'manifest.json')
    for key in ('initialization','observation_semantics','action_semantics'):
        if meta['versions'][key]!=versions[key]:raise ValueError('incompatible model: '+key)
    raw=(checkpoint/'learner.msgpack').read_bytes();sha=hashlib.sha256(raw).hexdigest()
    if sha!=meta['hashes']['learner.msgpack']:raise ValueError('checkpoint checksum mismatch')
    state=serialization.from_bytes(initialize_joint(c),raw)
    if int(state.bc_updates):raise ValueError('BC checkpoint not allowed')
    digest=lambda:hashlib.sha256(serialization.to_bytes(state)).hexdigest()
    before=digest()
    report=dict(status='RUNNING',scope='PPO_SAC_INFERENCE_WIRING_CHECK',
        ppo_policy='SCRIPTED_STAND_IN_NOT_TEAM_PPO',team_ppo_integrated=False,
        training_updates=0,performance_qualified=False,checkpoint_sha256=sha,
        model_updates=int(state.updates),versions=versions,action_names=ACTION_NAMES,
        episodes=[],physical_ticks=0,
        bridge_sha256=hashlib.sha256((ROOT/'src/autonav/integration/ppo_sac.py').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.mkdir(parents=True);write_json(a.output/'report.json',report)
    write_json(a.output/'plan.json',dict(configuration=str(a.configuration),manifest=str(a.manifest),checkpoint=str(checkpoint)))
    try:
        for mode in ACTION_NAMES:
            row=scenes.for_mode('train',mode)[0]
            e=FiveBehaviorEnvironment(ROOT/c['environment_configuration'])
            b=e.reset(at_frame(parse_scenario(Path(row['proto_path']).read_bytes()),row['start_frame']),seed=c['seed'])
            assert to_wire(e.candidates()[Maneuver(mode)][0])==row['candidates'][mode]['command']
            calls=[]
            def stand_in(observation):
                index=ACTION_NAMES.index(mode) if not calls else 0
                assert observation.action_mask[index]
                calls.append(dict(tick=e.tick,index=index));return index
            _,propose=make_policy(state,c['seed'],jax.devices('cpu')[0],deterministic=True)
            bridge=PPOSACBridge(e,stand_in,propose,command_selector(read_json(ROOT/c['selector_configuration'])),action_names=ACTION_NAMES)
            events=[]
            for _ in range(6):
                if b.terminated or b.truncated:break
                old_tick=e.tick;s=bridge.step(b);b=s.boundary
                if s.receipt is not None:assert s.receipt.accepted
                assert s.result is not None and e.tick==old_tick+1
                if s.policy_proposal is not None:
                    assert s.policy_proposal.command_id==s.result.executed_command_snapshot.command_id
                events.append(dict(tick=e.tick,command=to_wire(s.result.executed_command_snapshot),
                    receipt=to_wire(s.receipt) if s.receipt else None,
                    feedback=to_wire(b.feedback),source=s.result.source.value,
                    terminal_reason=to_wire(b.terminal_reason),check_reason=s.result.check_result.reason,
                    flags=list(s.result.event_flags)))
            report['episodes'].append(dict(scene_id=row['scene_id'],start_frame=row['start_frame'],initial_mode=mode,ppo_calls=calls,events=events))
            report['physical_ticks']+=len(events);write_json(a.output/'report.json',report)
            print(mode,len(events),'ticks; PPO calls',len(calls),flush=True)
        assert before==digest()
        report.update(status='COMPLETE',model_unchanged=True)
        write_json(a.output/'report.json',report)
        print('WIRING_VERIFIED_NOT_TEAM_PPO_VALIDATED',a.output/'report.json',flush=True)
    except BaseException as exc:
        report.update(status='FAILED',error=repr(exc));write_json(a.output/'report.json',report);raise


if __name__=='__main__':main()
