#!/usr/bin/env python3
"""Rebind cached development starts into a NEW manifest; never alter source data."""
from autonav.paths import repository_root
import argparse
import hashlib
import os
from pathlib import Path
import sys

ROOT=repository_root()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--environment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a new output directory')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    import time
    from autonav.scenarios.five_behavior_manifest import NativeScenes
    from autonav.io import read_json, write_json
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame, describe_candidates
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.scenarios.road_geometry import ResetRejected
    old=NativeScenes(a.manifest);source=read_json(a.manifest)
    out=a.output.resolve();out.mkdir(parents=True);(out/'candidates').mkdir()
    paths=[Path(__file__).resolve(),a.environment.resolve(),
           ROOT/'src/autonav/environment/five_behavior/environment.py',ROOT/'src/autonav/environment/five_behavior/obstruction.py']
    report=dict(status='RUNNING',scope='REBIND_EXISTING_DEVELOPMENT_STARTS_NOT_PERFORMANCE',
                source_manifest=str(a.manifest.resolve()),source_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                environment=str(a.environment.resolve()),source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                original_conditions=len(old.rows),resets=0,rows=[],excluded=[],binding_changes=[],
                policy_steps=0,learning_updates=0,qualified=False,independent_test_used=False)
    pool={}
    for row in old.rows:pool.setdefault((row['scene_id'],row['start_frame']),[]).append(row)
    start=time.monotonic();write_json(out/'report.json',report)
    try:
        for key,rows in pool.items():
            row=rows[0];raw=Path(row['proto_path']).read_bytes()
            proto=parse_scenario(raw)
            try:
                e=FiveBehaviorEnvironment(a.environment);e.reset(at_frame(proto,row['start_frame']),seed=0)
                report['resets']+=1;choices=describe_candidates(e)
                name=row['raw_sha256']+'.pb';(out/'candidates'/name).write_bytes(raw)
                for original in rows:
                    mode=original['mode'];candidate=choices.get(mode)
                    if not candidate or not candidate['eligible']:
                        report['excluded'].append(dict(scene_id=key[0],start_frame=key[1],mode=mode,reason='NO_LONGER_ELIGIBLE',current=choices.get(mode)))
                        continue
                    new={k:v for k,v in original.items() if k!='proto_path'}
                    new.update(candidates=choices,cached_proto='candidates/'+name,reset_verified=True)
                    report['rows'].append(new)
                    if original['candidates'][mode]['command']!=candidate['command']:
                        report['binding_changes'].append(dict(scene_id=key[0],start_frame=key[1],mode=mode,
                            before=original['candidates'][mode]['command'],after=candidate['command']))
            except ResetRejected as exc:
                report['excluded'].extend(dict(scene_id=key[0],start_frame=key[1],mode=r['mode'],reason=str(exc)) for r in rows)
            write_json(out/'report.json',report)
            print(f"reset {report['resets']}/{len(pool)} | retained {len(report['rows'])} | excluded {len(report['excluded'])}",flush=True)
        report['status']='COMPLETE'
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=str(exc));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-start;write_json(out/'report.json',report)
    manifest={k:v for k,v in source.items() if k not in ('rows','report_sha256','status')}
    manifest.update(status='RESET_VERIFIED_REBOUND_NOT_PERFORMANCE',
        report_sha256=hashlib.sha256((out/'report.json').read_bytes()).hexdigest(),rows=report['rows'],
        binding_configuration_sha256=hashlib.sha256(a.environment.read_bytes()).hexdigest())
    write_json(out/'manifest.json',manifest)
    print(out/'manifest.json',flush=True)


if __name__=='__main__':main()
