#!/usr/bin/env python3
"""Find raw map contexts before route filtering; no policy steps or synthetic data."""
from autonav.paths import repository_root
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

ROOT=repository_root()

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('JAX_PLATFORMS','cpu')
from autonav.scenarios.womd20 import raw_records, parse_scenario, validate_scenario
from autonav.scenarios.five_behavior_selection import development_split, logged_ego, LoggedCandidateProbe, describe_candidates
from autonav.environment.womd_control.geometry import project, wrap, build_route, arc


def context_geometry(p):
    lanes={int(f.id):f.lane for f in p.map_features if f.HasField('lane') and len(f.lane.polyline)>=2}
    xy={lid:np.array([(v.x,v.y) for v in lane.polyline]) for lid,lane in lanes.items()}
    ids=np.array(list(lanes),dtype=np.int64)
    low=np.array([v.min(axis=0) for v in xy.values()]);high=np.array([v.max(axis=0) for v in xy.values()])
    return lanes,xy,ids,low,high,[f for f in p.map_features if f.HasField('stop_sign')]


def contexts(p,frame,prepared=None):
    e=logged_ego(p.tracks[p.sdc_track_index],frame)
    if not 0<=e.speed<=15 or np.linalg.norm(e.acceleration)>6:return []
    lanes,points,ids,low,high,signs=prepared if prepared is not None else context_geometry(p)
    if not len(ids):return []
    current=[]
    nearby=ids[np.all((e.position>=low-2)&(e.position<=high+2),axis=1)]
    for lid in nearby:
        lid=int(lid);lane=lanes[lid];xy=points[lid]
        try:s,near,t=project(xy,e.position)
        except ValueError:continue
        if np.linalg.norm(near-e.position)<=2 and abs(wrap(np.arctan2(t[1],t[0])-e.yaw))<np.pi/6:
            current.append((lid,lane,xy,s))
    result=[]
    for lid,lane,xy,s in current:
        # Raw lane association is a search cue, never an accepted command.
        associated={lid}
        for successor in lane.exit_lanes:
            other=lanes.get(int(successor))
            if other is None or lid not in other.entry_lanes or not other.polyline:continue
            start=np.array([other.polyline[0].x,other.polyline[0].y])
            if np.linalg.norm(xy[-1]-start)<=1:associated.add(int(successor))
        light_states=p.dynamic_map_states[frame].lane_states if frame<len(p.dynamic_map_states) else []
        for light in light_states:
            if int(light.lane) not in associated or int(light.state) not in (1,4):continue
            point=np.array([light.stop_point.x,light.stop_point.y]);ds=project(xy,point)[0]-s
            if 3<ds<60:
                result.append(dict(kind='SIGNAL_RED',lane_id=lid,state=int(light.state),distance_m=float(ds)))
        for f in signs:
            if associated.intersection(f.stop_sign.lane):
                point=np.array([f.stop_sign.position.x,f.stop_sign.position.y]);ds=project(xy,point)[0]-s
                if 3<ds<60:result.append(dict(kind='STOP_SIGN',lane_id=lid,sign_id=int(f.id),distance_m=float(ds)))
        # A multi-entry successor is a raw convergence cue, not a lane-change label.
        seen=set();current_lane=lid;distance=-s;chain=[]
        for _ in range(8):
            if current_lane in seen or current_lane not in lanes:break
            seen.add(current_lane);node=lanes[current_lane];chain.append(current_lane)
            if len(node.entry_lanes)>1 and 0<distance<=80:
                result.append(dict(kind='MERGE_TOPOLOGY_CUE',lane_id=lid,join_lane_id=current_lane,
                    distance_m=float(distance),path=chain.copy(),join_interpolating=bool(node.interpolating),
                    entry_lanes=list(map(int,node.entry_lanes))))
                break
            distance+=float(arc(points[current_lane])[-1])
            if distance>80 or len(node.exit_lanes)!=1:break
            current_lane=int(node.exit_lanes[0])
    return result


def diagnose(p,frame):
    traces=[];code=build_route.__code__
    def trace(f,event,arg):
        if f.f_code is not code:return None
        if event=='exception':
            v=f.f_locals;lane=v.get('lane')
            traces.append(dict(line=f.f_lineno,error=str(arg[1]),lane_id=int(v['lane_id']) if 'lane_id' in v else None,
                route_lane_ids=list(map(int,v.get('lane_ids',[]))),
                interpolating=bool(lane.interpolating) if lane is not None else None,
                center_points=len(v.get('center',[])),goal_s=v.get('goal_s'),start_s=v.get('start_s')))
        return trace
    before=sys.gettrace()
    try:
        sys.settrace(trace)
        e=LoggedCandidateProbe().prepare(p,frame)
        candidates=e.candidates()
        return dict(status='ROUTE_OK',candidates=describe_candidates(e),route_lane_ids=list(e.route.lane_ids),traces=traces)
    except ValueError as exc:return dict(status='REJECTED',error=str(exc),traces=traces)
    finally:sys.settrace(before)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--start-shard',type=int,default=0);a.add_argument('--shards',type=int,default=20)
    a.add_argument('--per-kind-split',type=int,default=10)
    a.add_argument('--eligible-only',action='store_true')
    a.add_argument('--frame-stride',type=int,default=20)
    a.add_argument('--kinds',nargs='+',choices=['SIGNAL_RED','STOP_SIGN','MERGE_TOPOLOGY_CUE'],
                   default=['SIGNAL_RED','STOP_SIGN','MERGE_TOPOLOGY_CUE'])
    args=a.parse_args()
    if min(args.shards,args.frame_stride,args.per_kind_split)<1 or args.start_shard<0 or args.start_shard+args.shards>1000:
        a.error('positive bounds within the 1000-shard source required')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('local outputs path required')
    out.mkdir(parents=True,exist_ok=False);(out/'candidates').mkdir()
    report=dict(status='RUNNING',started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        scope='NATIVE_CANDIDATE_PREFILTER' if args.eligible_only else 'RAW_MAP_CONTEXT_CUES_NOT_TRAINING_ELIGIBILITY',
        policy_steps=0,learning_updates=0,frame_stride=args.frame_stride,kinds=args.kinds,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'src/autonav/environment/womd_control/geometry.py',ROOT/'src/autonav/environment/five_behavior/environment.py',ROOT/'src/autonav/environment/five_behavior/routes.py']},
        rows=[],scanned_shards=[],scanned_development_scenes=0,held_out_skipped=0)
    groups={};errors=Counter();started=time.monotonic()
    def save():
        report.update(errors=dict(errors),elapsed_seconds=time.monotonic()-started)
        temp=out/'report.tmp';temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');temp.replace(out/'report.json')
    try:
        for shard in range(args.start_shard,args.start_shard+args.shards):
            source=args.root/f'training_20s.tfrecord-{shard:05d}-of-01000'
            for index,raw in enumerate(raw_records(source)):
                p=parse_scenario(raw);split,bucket=development_split(p.scenario_id)
                if split=='test':report['held_out_skipped']+=1;continue
                report['scanned_development_scenes']+=1
                try:validate_scenario(p)
                except ValueError as exc:errors[str(exc)]+=1;continue
                prepared=context_geometry(p)
                for frame in range(max(2,p.current_time_index),len(p.timestamps_seconds)-60,args.frame_stride):
                    try:cs=contexts(p,frame,prepared)
                    except ValueError as exc:errors[str(exc)]+=1;continue
                    useful=[c for c in cs if c['kind'] in args.kinds and p.scenario_id not in groups.get((split,c['kind']),set())
                            and len(groups.get((split,c['kind']),set()))<args.per_kind_split]
                    if not useful:continue
                    diagnosis=diagnose(p,frame)
                    if args.eligible_only:
                        candidates=diagnosis.get('candidates',{})
                        stop=candidates.get('STOP',{})
                        found={stop.get('evidence',{}).get('classification')} if stop.get('eligible') else set()
                        if candidates.get('MERGE',{}).get('eligible'):found.add('MERGE_TOPOLOGY_CUE')
                        useful=[c for c in useful if c['kind'] in found]
                        if not useful:
                            errors[diagnosis.get('error','NO_NATIVE_TARGET_COMMAND')]+=1
                            continue
                    name=f'{shard:05d}-{index:05d}.pb';(out/'candidates'/name).write_bytes(raw)
                    row=dict(scene_id=p.scenario_id,split=split,bucket=bucket,start_frame=frame,
                        source_shard=source.name,record_index=index,raw_sha256=hashlib.sha256(raw).hexdigest(),
                        cached_proto='candidates/'+name,contexts=useful,diagnosis=diagnosis)
                    report['rows'].append(row)
                    for c in useful:groups.setdefault((split,c['kind']),set()).add(p.scenario_id)
            report['scanned_shards'].append(shard);save()
            print(shard,{str(k):len(v) for k,v in groups.items()},flush=True)
            if all(len(groups.get((s,k),set()))>=args.per_kind_split for s in ['train','validation']
                   for k in args.kinds):break
        report['status']='COMPLETE'
    except KeyboardInterrupt:report['status']='INTERRUPTED'
    except Exception as exc:report.update(status='FAILED',error=repr(exc));raise
    finally:
        report['finished_at']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat();save()
    return 0 if report['status']=='COMPLETE' else 1

if __name__=='__main__':raise SystemExit(main())
