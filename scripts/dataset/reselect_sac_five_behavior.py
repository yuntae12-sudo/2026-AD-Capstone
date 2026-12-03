#!/usr/bin/env python3
"""Reselect real WOMD development scenes; no policy rollout, teacher, or learner.

screen: logged frames + production geometry/command prefilter, never certified.
verify: real Waymax reset of shortlisted frames, producing a separate manifest.
"""
from autonav.paths import repository_root
import argparse
from collections import Counter
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = repository_root()

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

from autonav.scenarios.five_behavior_selection import LoggedCandidateProbe, at_frame, describe_candidates, development_split
from autonav.scenarios.womd20 import parse_scenario, raw_records
from autonav.environment.womd_control.geometry import ResetRejected

MODES = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def provenance():
    paths = [Path(__file__), ROOT/'src/autonav/scenarios/five_behavior_selection.py',
             ROOT/'src/autonav/scenarios/womd20.py', ROOT/'configs/experiments/sac_five_behavior_v1.json']
    for folder in ['src/autonav/environment/five_behavior', 'src/autonav/environment/womd_control', 'src/autonav/contracts']:
        paths.extend(sorted((ROOT/folder).rglob('*.py')))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def coverage(rows):
    return {s: {m: len({r['scene_id'] for r in rows if r['split'] == s and
                        r['candidates'].get(m, {}).get('eligible', False)}) for m in MODES}
            for s in ('train', 'validation')}


def stop_coverage(rows):
    return {s: {kind: len({r['scene_id'] for r in rows if r['split']==s and
        r['candidates'].get('STOP',{}).get('eligible') and
        r['candidates']['STOP'].get('evidence',{}).get('classification')==kind})
        for kind in ('TRAFFIC_QUEUE','SIGNAL_RED','SIGNAL_CAUTION_OR_FLASHING','STOP_SIGN')}
        for s in ('train','validation')}


def fresh_output(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT/'outputs'):
        raise ValueError('output must be under repository outputs/')
    path.mkdir(parents=True, exist_ok=False)
    return path


def base_report(scope):
    return dict(status='RUNNING', scope=scope, started_at=now(),
        branch=subprocess.check_output(['git','branch','--show-current'], cwd=ROOT,text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=provenance(), split_version='split_v2',
        group_status='scenario_fallback_overlap_unverified',
        policy_steps=0, learning_updates=0, independent_test_used=False,
        synthetic_stop_goals=0, qualified=False, rows=[])


def screen(args):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    out = fresh_output(args.output)
    (out/'candidates').mkdir()
    report = base_report('LOGGED_STATE_PREFILTER_NOT_RESET_VERIFIED')
    report.update(root=str(args.root.resolve()), prior_inventory=str(args.prior_inventory.resolve()),
        frame_stride=args.frame_stride, minimum_remaining_ticks=args.minimum_remaining_ticks,
        selection='prior merge/intersection exclusions plus route candidates' if not args.all_development else 'all development records',
        old_screen_hashes={}, scanned_shards=[], source_records_read=0,
        selected_scenes=0, attempted_frames=0, rejections={}, failed_records=[])
    rejections = Counter()
    started = time.monotonic()
    write(out/'report.json', report)
    try:
        with (out/'attempts.jsonl').open('w') as attempts:
            for shard_id in range(args.start_shard, args.start_shard + args.shards):
                old_path = args.prior_inventory/f'screen-{shard_id:05d}.json'
                old = json.loads(old_path.read_text())
                path = args.root/old['source_shard']
                stat = path.stat()
                if old['source_fingerprint'] != dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns):
                    raise ValueError('source fingerprint changed: '+str(path))
                report['old_screen_hashes'][old_path.name] = sha(old_path)
                selected = {r['record_index']: r for r in old['rows'] if r.get('split') in ('train','validation')
                    and (args.all_development or r.get('status') == 'ROUTE_CANDIDATE'
                         or r.get('reason') == 'MERGE_OR_INTERSECTION_OUTSIDE_INITIAL_ODD')}
                if not selected:
                    report['scanned_shards'].append(shard_id)
                    continue
                for index, raw in enumerate(raw_records(path)):
                    report['source_records_read'] += 1
                    if index not in selected:
                        continue
                    old_row = selected[index]
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != old_row['raw_sha256']:
                        raise ValueError('raw digest mismatch')
                    scenario = parse_scenario(raw)
                    sid = scenario.scenario_id
                    split, bucket = development_split(sid)
                    if sid != old_row['scene_id'] or split != old_row['split'] or split == 'test':
                        raise ValueError('source identity/split mismatch')
                    report['selected_scenes'] += 1
                    first = max(2, scenario.current_time_index)
                    for frame in range(first, len(scenario.timestamps_seconds)-args.minimum_remaining_ticks, args.frame_stride):
                        report['attempted_frames'] += 1
                        row = dict(scene_id=sid, group_id=sid, split=split, bucket=bucket,
                            source_shard=path.name, record_index=index, raw_sha256=digest,
                            original_current_time_index=int(scenario.current_time_index), start_frame=frame,
                            remaining_ticks=len(scenario.timestamps_seconds)-1-frame,
                            prior_reason=old_row.get('reason',old_row.get('status')))
                        try:
                            e = LoggedCandidateProbe().prepare(scenario, frame)
                            row.update(candidates=describe_candidates(e), neighbor_errors=e.neighbor_errors,
                                       route_lane_ids=list(e.route.lane_ids), ego_speed_mps=float(e.ego.speed))
                            name = f'{shard_id:05d}-{index:05d}.pb'
                            if not (out/'candidates'/name).exists():
                                (out/'candidates'/name).write_bytes(raw)
                            row['cached_proto'] = 'candidates/'+name
                            report['rows'].append(row)
                        except (ResetRejected, ValueError) as exc:
                            row['rejection'] = str(exc)
                            rejections[str(exc)] += 1
                        attempts.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    attempts.flush()
                report['scanned_shards'].append(shard_id)
                report.update(rejections=dict(rejections), coverage=coverage(report['rows']),
                              elapsed_seconds=time.monotonic()-started, updated_at=now())
                write(out/'report.json', report)
                print(json.dumps(dict(shard=shard_id,scenes=report['selected_scenes'],
                    frames=report['attempted_frames'],coverage=report['coverage'],seconds=round(report['elapsed_seconds'],1))),flush=True)
        report['status'] = 'SCREEN_COMPLETE'
    except KeyboardInterrupt:
        report['status'] = 'INTERRUPTED'
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        report.update(finished_at=now(),rejections=dict(rejections),coverage=coverage(report['rows']),
                      elapsed_seconds=time.monotonic()-started)
        if provenance() != report['source_sha256']:
            report['status'] = 'INVALIDATED_SOURCE_CHANGED'
        write(out/'report.json', report)
    return 0 if report['status']=='SCREEN_COMPLETE' else 1


def verify(args):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    out = fresh_output(args.output)
    report = base_report('REAL_WAYMAX_RESET_NATIVE_COMMANDS_NOT_DRIVING_PERFORMANCE')
    report.update(seed=0,platform='cpu',input_reports={str(p.resolve()):sha(p) for p in args.reports},
                  excluded=[],prefilter_disagreements=[],limit_per_mode_split=args.limit_per_mode_split)
    pool = {}
    for path in args.reports:
        source = json.loads(path.read_text())
        if source['status'] != 'SCREEN_COMPLETE' or source['source_sha256'] != report['source_sha256']:
            raise ValueError('screen incomplete or source changed; rescreen before verification')
        for r in source['rows']:
            key=(r['scene_id'],r['start_frame'])
            if key in pool and pool[key][0]['raw_sha256'] != r['raw_sha256']:
                raise ValueError('conflicting scene bytes')
            pool[key]=(r,path.parent)
    chosen = {}
    # Prioritize scarce new modes. Count unique scenes, not reset attempts.
    for split in ('train','validation'):
        groups=[('MERGE',None),('AVOID',None),('STOP','SIGNAL_RED'),
                ('STOP','SIGNAL_CAUTION_OR_FLASHING'),('STOP','STOP_SIGN'),
                ('STOP','TRAFFIC_QUEUE'),('FOLLOW',None),('KEEP',None)]
        for mode, stop_kind in groups:
            seen = set()
            for key,(row,parent) in sorted(pool.items()):
                if row['split'] != split or row['scene_id'] in seen or not row['candidates'].get(mode,{}).get('eligible'):
                    continue
                if stop_kind and row['candidates'][mode].get('evidence',{}).get('classification')!=stop_kind:
                    continue
                if len(seen) >= args.limit_per_mode_split:
                    break
                seen.add(row['scene_id']); chosen[key]=(row,parent)
    (out/'candidates').mkdir()
    write(out/'report.json',report)
    try:
        for number,(key,(row,parent)) in enumerate(chosen.items(),1):
            cache=(parent/row['cached_proto']).resolve()
            if not cache.is_relative_to(parent.resolve()) or sha(cache)!=row['raw_sha256']:
                raise ValueError('invalid cached path/digest')
            scenario=parse_scenario(cache.read_bytes())
            if scenario.scenario_id!=row['scene_id'] or development_split(scenario.scenario_id)[0]!=row['split']:
                raise ValueError('cached scene/split mismatch')
            try:
                e=FiveBehaviorEnvironment()
                boundary=e.reset(at_frame(scenario,row['start_frame']),seed=0)
                if e.start_frame!=row['start_frame']:
                    raise ValueError('reset shifted requested frame')
                native=describe_candidates(e)
                accepted={m:d for i,m in enumerate(MODES) if (d:=native.get(m)) is not None
                          and bool(boundary.ppo_observation.action_mask[i])}
                actual={m for m,d in accepted.items() if d['eligible']}
                predicted={m for m,d in row['candidates'].items() if d['eligible']}
                if actual!=predicted:
                    report['prefilter_disagreements'].append(dict(scene_id=row['scene_id'],frame=row['start_frame'],
                                                                 prefilter=sorted(predicted),actual=sorted(actual)))
                name=cache.name
                (out/'candidates'/name).write_bytes(cache.read_bytes())
                report['rows'].append(dict(row,cached_proto='candidates/'+name,candidates=accepted,
                    reset_verified=True,source_timestamp=float(e.source_timestamp),
                    stop_goal_origin='native_map_or_current_objects_only'))
            except (ResetRejected,ValueError) as exc:
                report['excluded'].append(dict(scene_id=row['scene_id'],split=row['split'],
                    start_frame=row['start_frame'],reason=str(exc)))
            report.update(coverage=coverage(report['rows']),stop_coverage=stop_coverage(report['rows']),updated_at=now())
            write(out/'report.json',report)
            print(f'reset {number}/{len(chosen)} coverage={report["coverage"]}',flush=True)
            if number%10==0:
                jax.clear_caches();gc.collect()
        report['status']='RESET_COVERAGE_PRESENT' if all(n>0 for v in coverage(report['rows']).values() for n in v.values()) else 'INSUFFICIENT_MODE_COVERAGE'
    except KeyboardInterrupt:
        report['status']='INTERRUPTED'
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc))
        raise
    finally:
        report.update(finished_at=now(),coverage=coverage(report['rows']),stop_coverage=stop_coverage(report['rows']))
        if provenance()!=report['source_sha256']:
            report['status']='INVALIDATED_SOURCE_CHANGED'
        write(out/'report.json',report)
        manifest=dict(schema_version='five_behavior_scene_manifest_v1',split_version='split_v2',
            status=report['status'],scope=report['scope'],report_sha256=sha(out/'report.json'),
            group_status=report['group_status'],rows=[dict(r,mode=m) for r in report['rows']
                for m,d in r['candidates'].items() if d['eligible']])
        write(out/'manifest.json',manifest)
    return 0 if report['status']=='RESET_COVERAGE_PRESENT' else 1


def rescreen(args):
    """Re-evaluate unchanged cached bytes, never reuse old eligibility labels.

    Finished exploratory scans may be invalidated by a source update. Their raw
    data can still be inspected after identity/digest checks. The new report
    explicitly covers only their saved scene/frame candidates, not all WOMD.
    """
    out=fresh_output(args.output);(out/'candidates').mkdir()
    report=base_report('CACHED_RAW_CANDIDATES_RESCREEN_NOT_FULL_DATASET_SEARCH')
    report.update(input_reports={},attempted_frames=0,rejections={})
    pool={};errors=Counter()
    for path in args.reports:
        previous=json.loads(path.read_text())
        if previous['status'] not in ('COMPLETE','SCREEN_COMPLETE','INVALIDATED_SOURCE_CHANGED','INTERRUPTED') or not previous.get('finished_at'):
            raise ValueError('finished source scan required: '+str(path))
        report['input_reports'][str(path.resolve())]=dict(sha256=sha(path),status=previous['status'],
            source_sha256=previous.get('source_sha256'),scope=previous.get('scope'))
        for row in previous['rows']:
            previous_row=pool.get((row['scene_id'],row['start_frame']))
            if previous_row and previous_row[0]['raw_sha256']!=row['raw_sha256']:
                raise ValueError('conflicting scene bytes')
            pool.setdefault((row['scene_id'],row['start_frame']),(row,path.parent))
    write(out/'report.json',report)
    try:
        with (out/'attempts.jsonl').open('w') as attempts:
            for key,(old,parent) in sorted(pool.items()):
                cache=(parent/old['cached_proto']).resolve()
                if not cache.is_relative_to(parent.resolve()) or sha(cache)!=old['raw_sha256']:
                    raise ValueError('invalid raw cache')
                raw=cache.read_bytes();p=parse_scenario(raw);split,bucket=development_split(p.scenario_id)
                if p.scenario_id!=old['scene_id'] or split!=old['split'] or split=='test':
                    raise ValueError('cached scene/split mismatch')
                frame=int(old['start_frame']);report['attempted_frames']+=1
                row={k:old[k] for k in ('scene_id','split','source_shard','record_index','raw_sha256','start_frame')}
                row.update(group_id=p.scenario_id,bucket=bucket,original_current_time_index=int(p.current_time_index),
                           remaining_ticks=len(p.timestamps_seconds)-1-frame)
                try:
                    e=LoggedCandidateProbe().prepare(p,frame)
                    name=old['raw_sha256']+'.pb';(out/'candidates'/name).write_bytes(raw)
                    row.update(cached_proto='candidates/'+name,candidates=describe_candidates(e),
                               route_lane_ids=list(e.route.lane_ids),ego_speed_mps=float(e.ego.speed),neighbor_errors=e.neighbor_errors)
                    report['rows'].append(row)
                except (ValueError,ResetRejected) as exc:row['rejection']=str(exc);errors[str(exc)]+=1
                attempts.write(json.dumps(row,allow_nan=False)+'\n')
                if report['attempted_frames']%100==0:
                    print(report['attempted_frames'],coverage(report['rows']),flush=True)
        report['status']='SCREEN_COMPLETE'
    except KeyboardInterrupt:report['status']='INTERRUPTED'
    except Exception as exc:report.update(status='FAILED',error=repr(exc));raise
    finally:
        report.update(finished_at=now(),rejections=dict(errors),coverage=coverage(report['rows']),stop_coverage=stop_coverage(report['rows']))
        if provenance()!=report['source_sha256']:report['status']='INVALIDATED_SOURCE_CHANGED'
        write(out/'report.json',report)
    return 0 if report['status']=='SCREEN_COMPLETE' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('screen')
    s.add_argument('--root',type=Path,required=True)
    s.add_argument('--prior-inventory',type=Path,required=True)
    s.add_argument('--start-shard',type=int,default=0)
    s.add_argument('--shards',type=int,default=20)
    s.add_argument('--frame-stride',type=int,default=20)
    s.add_argument('--minimum-remaining-ticks',type=int,default=60)
    s.add_argument('--all-development',action='store_true')
    v=sub.add_parser('verify')
    v.add_argument('--reports',type=Path,nargs='+',required=True)
    v.add_argument('--limit-per-mode-split',type=int,default=10)
    r=sub.add_parser('rescreen');r.add_argument('--reports',type=Path,nargs='+',required=True)
    for q in (s,v,r):q.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='screen' and (args.start_shard<0 or args.shards<1 or args.frame_stride<1 or args.minimum_remaining_ticks<51):
        p.error('invalid shard/frame/horizon bounds')
    if args.command=='verify' and args.limit_per_mode_split<1:
        p.error('positive limit required')
    return {'screen':screen,'verify':verify,'rescreen':rescreen}[args.command](args)


if __name__=='__main__':
    raise SystemExit(main())
