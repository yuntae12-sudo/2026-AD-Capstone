#!/usr/bin/env python3
"""Copy frozen conditions and reset-check an approved evaluation-only addition."""
from autonav.paths import repository_root
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=repository_root()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','candidate','environment','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a new output directory')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    from autonav.scenarios.five_behavior_manifest import NativeScenes
    from autonav.io import write_json
    from autonav.scenarios.supplemental_evaluation import policy, VERSION
    from autonav.scenarios.five_behavior_selection import at_frame, describe_candidates, development_split
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.contracts.planning import Maneuver
    old=NativeScenes(a.manifest);base=json.loads(a.manifest.read_text());registry,registry_sha=policy()
    raw=a.candidate.read_bytes();proto=parse_scenario(raw)
    registration=next(x for x in registry['scenes'] if x['scene_id']==proto.scenario_id)
    assert hashlib.sha256(raw).hexdigest()==registration['raw_sha256']
    assert all(r['scene_id']!=proto.scenario_id and r['group_id']!=registration['group_id'] for r in old.rows)
    a.output.mkdir(parents=True);(a.output/'candidates').mkdir()
    report=dict(status='RUNNING',scope='APPROVED_SUPPLEMENTAL_DEVELOPMENT_RESET_REGISTRATION',
        source_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        registry_sha256=registry_sha,original_conditions=len(old.rows),original_conditions_changed=0,
        resets=0,policy_ticks=0,optimizer_updates=0,not_independent_test=True,rows=[])
    start=time.monotonic()
    try:
        checked={}
        for row in old.rows:
            key=(row['scene_id'],row['start_frame'])
            original_raw=Path(row['proto_path']).read_bytes()
            if key not in checked:
                e=FiveBehaviorEnvironment(a.environment);e.reset(at_frame(parse_scenario(original_raw),row['start_frame']),seed=0)
                checked[key]=describe_candidates(e);report['resets']+=1
            assert checked[key][row['mode']]['command']==row['candidates'][row['mode']]['command']
            copied={k:v for k,v in row.items() if k!='proto_path'}
            dest=a.output/copied['cached_proto'];dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.write_bytes(original_raw)
            report['rows'].append(copied)
        for frame,mode in registration['conditions']:
            e=FiveBehaviorEnvironment(a.environment);b=e.reset(at_frame(proto,frame),seed=0)
            choices=describe_candidates(e);assert choices[mode]['eligible']
            receipt,_=e.select(Maneuver(mode),b.token);assert receipt.accepted
            split,bucket=development_split(proto.scenario_id)
            name='candidates/'+registration['raw_sha256']+'.pb';(a.output/name).write_bytes(raw)
            row=dict(registration,split='validation',bucket=bucket,original_hash_split=split,
                source_split='official_validation',start_frame=frame,mode=mode,evaluation_only=True,
                evaluation_scope='SUPPLEMENTAL_DEVELOPMENT_NOT_INDEPENDENT_TEST',
                cached_proto=name,candidates=choices,reset_verified=True,
                stop_goal_origin='native_map_or_current_objects_only',
                original_current_time_index=int(proto.current_time_index),
                remaining_ticks=len(proto.timestamps_seconds)-frame-1)
            row.pop('conditions');report['rows'].append(row);report['resets']+=1
        assert hashlib.sha256(a.manifest.read_bytes()).hexdigest()==report['source_manifest_sha256']
        report.update(status='COMPLETE',elapsed_seconds=time.monotonic()-start)
        write_json(a.output/'report.json',report)
        manifest={k:v for k,v in base.items() if k not in ('rows','report_sha256','split_version','status')}
        manifest.update(split_version=VERSION,supplemental_registry_sha256=registry_sha,
            status='RESET_VERIFIED_WITH_SUPPLEMENTAL_DEVELOPMENT_ONLY',
            binding_configuration_sha256=hashlib.sha256(a.environment.read_bytes()).hexdigest(),
            report_sha256=hashlib.sha256((a.output/'report.json').read_bytes()).hexdigest(),rows=report['rows'])
        write_json(a.output/'manifest.json',manifest)
        verified=NativeScenes(a.output/'manifest.json')
        assert len(verified.rows)==len(old.rows)+len(registration['conditions'])
        assert all(r['scene_id']!=proto.scenario_id for r in verified.rows if r['split']=='train')
        print('COMPLETE',json.dumps(verified.coverage()),flush=True)
    except BaseException as exc:
        report.update(status='FAILED',error=repr(exc));write_json(a.output/'report.json',report);raise

if __name__=='__main__':main()
