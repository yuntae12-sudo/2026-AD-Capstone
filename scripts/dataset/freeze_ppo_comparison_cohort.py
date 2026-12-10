"""Freeze an outcome-blind development cohort, excluding recorded scene IDs.

Availability strata are diagnostics, not an estimate of natural traffic frequency.
No policy is loaded or stepped. Unknown geographic group overlap prevents an
independent-test claim even when every recorded scene ID is disjoint.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from autonav.io import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    exclusions=p.add_mutually_exclusive_group(required=True)
    exclusions.add_argument('--prior-files',type=Path)
    exclusions.add_argument('--excluded-scenes',type=Path)
    p.add_argument('--start-shard',type=int,default=990)
    p.add_argument('--shards',type=int,default=10)
    p.add_argument('--general',type=int,default=8)
    p.add_argument('--merge',type=int,default=2)
    p.add_argument('--avoid',type=int,default=2)
    p.add_argument('--root',type=Path,help='WOMD shard directory; defaults to the shared WOMD root')
    a=p.parse_args()
    if a.root is None:
        from autonav.scenarios.womd20 import DEFAULT_ROOT
        a.root=DEFAULT_ROOT
    if min(a.start_shard,a.general,a.merge,a.avoid)<0 or a.shards<1 or a.start_shard+a.shards>1000:
        p.error('invalid shard range or quota')
    a.output.mkdir(parents=True,exist_ok=False)
    exclusion_input=a.prior_files or a.excluded_scenes
    configuration=Path('configs/environment/five_behavior_development.json')
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        source_shards=list(range(a.start_shard,a.start_shard+a.shards)),frame_stride=20,minimum_remaining_ticks=55,
        quotas={'general':a.general,'MERGE':a.merge,'AVOID':a.avoid},seed=0,
        split='existing hash validation only; train/test excluded',
        selection='source order; earliest reset-valid frame satisfying first unmet stratum; unique scene IDs',
        exclusion_input=str(exclusion_input),exclusion_input_sha256=hashlib.sha256(exclusion_input.read_bytes()).hexdigest(),
        configuration=str(configuration),configuration_sha256=hashlib.sha256(configuration.read_bytes()).hexdigest(),
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in [*Path('src/autonav').rglob('*.py'),Path(__file__)]},
        independent_test=False,group_status='scenario_fallback_overlap_unverified',
        policy_steps=0,learning_updates=0)
    write_json(a.output/'plan.json',plan)
    (a.output/'exclusion-input.txt').write_bytes(exclusion_input.read_bytes())
    (a.output/'selector-source.py').write_bytes(Path(__file__).read_bytes())
    excluded=set(json.loads(a.excluded_scenes.read_text())) if a.excluded_scenes else set()
    inputs={};errors=[]
    pattern=re.compile(rb'"(?:scene_id|scenario_id|group_id)"\s*:\s*"([0-9a-f]+)"')
    for name in a.prior_files.read_text().splitlines() if a.prior_files else []:
        path=Path(name)
        if path.suffix!='.json':continue
        try:
            raw=path.read_bytes();excluded.update(x.decode() for x in pattern.findall(raw))
            inputs[name]=hashlib.sha256(raw).hexdigest()
        except OSError as exc:errors.append(dict(path=name,error=str(exc)))
    if errors:
        write_json(a.output/'exclusion-errors.json',errors)
        raise ValueError('prior inventory could not be fully read')
    write_json(a.output/'exclusion-inputs.json',inputs)
    write_json(a.output/'excluded-scenes.json',sorted(excluded))
    print('Excluded recorded scene IDs:',len(excluded),flush=True)
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    from autonav.scenarios.womd20 import raw_records,parse_scenario
    from autonav.scenarios.five_behavior_selection import development_split,LoggedCandidateProbe,at_frame,describe_candidates
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.road_geometry import ResetRejected
    rows=[];counts=Counter();rejections=Counter();records=0
    (a.output/'candidates').mkdir()
    with (a.output/'attempts.jsonl').open('x') as attempts:
        for shard in plan['source_shards']:
            path=a.root/f'training_20s.tfrecord-{shard:05d}-of-01000'
            for index,raw in enumerate(raw_records(path)):
                records+=1;scenario=parse_scenario(raw);sid=scenario.scenario_id
                split,bucket=development_split(sid)
                if sid in excluded or split!='validation':continue
                for frame in range(max(2,scenario.current_time_index),len(scenario.timestamps_seconds)-55,20):
                    attempt=dict(scene_id=sid,source_shard=path.name,record_index=index,start_frame=frame)
                    try:
                        probe=LoggedCandidateProbe(configuration).prepare(scenario,frame)
                        candidates=describe_candidates(probe)
                        stratum=next((key for key,quota in plan['quotas'].items() if counts[key]<quota
                            and (key=='general' or candidates.get(key,{}).get('eligible'))),None)
                        if stratum is None:continue
                        env=FiveBehaviorEnvironment(configuration)
                        boundary=env.reset(at_frame(scenario,frame),seed=plan['seed'])
                        if not boundary.needs_ppo_action:raise ValueError('NO_INITIAL_DECISION')
                        candidates=describe_candidates(env)
                        if stratum!='general' and not candidates.get(stratum,{}).get('eligible'):
                            raise ValueError('PREFILTER_RESET_DISAGREEMENT')
                        digest=hashlib.sha256(raw).hexdigest();proto=a.output/'candidates'/f'{digest}.pb'
                        proto.write_bytes(raw)
                        row=dict(attempt,raw_sha256=digest,proto=str(proto.resolve()),group_id=sid,
                            split=split,bucket=bucket,stratum=stratum,reset_verified=True,
                            available_actions=[k for k,v in candidates.items() if v['eligible']],
                            original_current_time_index=scenario.current_time_index,
                            remaining_ticks=len(scenario.timestamps_seconds)-frame-1)
                        rows.append(row);excluded.add(sid);counts[stratum]+=1
                        attempt.update(status='SELECTED',stratum=stratum)
                    except (ResetRejected,ValueError) as exc:
                        attempt.update(status='REJECTED',reason=str(exc));rejections[str(exc)]+=1
                    attempts.write(json.dumps(attempt)+'\n');attempts.flush()
                    if attempt['status']=='SELECTED':break
                write_json(a.output/'progress.json',dict(records=records,selected=len(rows),counts=dict(counts),rejections=dict(rejections)))
                if all(counts[k]>=v for k,v in plan['quotas'].items()):break
            print('shard',shard,'records',records,'counts',dict(counts),flush=True)
            if all(counts[k]>=v for k,v in plan['quotas'].items()):break
    write_json(a.output/'manifest.json',dict(schema='ppo-five-behavior-development-v1',rows=rows,
        independent_test=False,selection_plan_sha256=hashlib.sha256((a.output/'plan.json').read_bytes()).hexdigest()))
    write_json(a.output/'report.json',dict(status='COHORT_FROZEN',selected_conditions=len(rows),
        unique_scenes=len({r['scene_id'] for r in rows}),counts=dict(counts),quota_complete=all(counts[k]>=v for k,v in plan['quotas'].items()),
        prior_scene_overlap=0,prior_metadata_files=len(inputs),records=records,rejections=dict(rejections),
        independent_test=False,policy_steps=0,limitations=['Geographic/log-segment grouping unavailable','Exclusion covers recorded JSON metadata, not undocumented prior exposure']))


if __name__=='__main__':main()
