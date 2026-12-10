#!/usr/bin/env python3
"""Audit adjacent converging WOMD lanes before the SAC speed/route filters.

This is a map/initial-state inventory, not policy execution or merge success.
"""
from autonav.paths import repository_root
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import numpy as np

ROOT=repository_root()

os.environ.setdefault('JAX_PLATFORMS','cpu')
from autonav.scenarios.womd20 import raw_records, parse_scenario
from autonav.scenarios.five_behavior_selection import development_split, logged_ego, LoggedCandidateProbe, describe_candidates
from autonav.scenarios.road_geometry import project, wrap
from autonav.environment.five_behavior.routes import merge_join
from autonav.provenance import selection_source_hashes
from autonav.io import write_json as write


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--start-shard',type=int,default=0);a.add_argument('--shards',type=int,default=20)
    a.add_argument('--splits',nargs='+',choices=['train','validation'],default=['train','validation'])
    args=a.parse_args()
    if args.shards<1 or args.start_shard<0:a.error('invalid shard bounds')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('local outputs required')
    out.mkdir(parents=True,exist_ok=False);(out/'candidates').mkdir()
    source=selection_source_hashes(ROOT, ROOT/'scripts/dataset/reselect_sac_five_behavior.py');source[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report=dict(status='RUNNING',scope='ADJACENT_CONVERGENCE_BEFORE_ODD_FILTER_NOT_DRIVING_PERFORMANCE',
        started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),source_sha256=source,
        policy_steps=0,learning_updates=0,frame_stride=20,requested_splits=args.splits,
        rows=[],scanned_shards=[],development_scenes=0,held_out_skipped=0,other_development_skipped=0)
    errors=Counter();started=time.monotonic()
    try:
        for shard in range(args.start_shard,args.start_shard+args.shards):
            path=args.root/f'training_20s.tfrecord-{shard:05d}-of-01000'
            for index,raw in enumerate(raw_records(path)):
                p=parse_scenario(raw);split,bucket=development_split(p.scenario_id)
                if split=='test':report['held_out_skipped']+=1;continue
                if split not in args.splits:report['other_development_skipped']+=1;continue
                report['development_scenes']+=1
                lanes={int(f.id):f.lane for f in p.map_features if f.HasField('lane') and len(f.lane.polyline)>=2}
                if not lanes:continue
                xy={lid:np.array([(v.x,v.y) for v in lane.polyline]) for lid,lane in lanes.items()}
                ids=np.concatenate([np.full(len(points),lid) for lid,points in xy.items()])
                points=np.concatenate(list(xy.values()))
                for frame in range(max(2,p.current_time_index),len(p.timestamps_seconds)-60,20):
                    try:e=logged_ego(p.tracks[p.sdc_track_index],frame)
                    except ValueError as exc:errors[str(exc)]+=1;continue
                    nearby=set(ids[np.sum((points-e.position)**2,axis=1)<4])
                    cues=[]
                    for lid in nearby:
                        lane=lanes[lid];s,near,t=project(xy[lid],e.position)
                        if abs(wrap(np.arctan2(t[1],t[0])-e.yaw))>np.pi/6:continue
                        node=int(np.argmin(np.linalg.norm(xy[lid]-e.position,axis=1)))
                        for side in ['left','right']:
                            for n in getattr(lane,side+'_neighbors'):
                                if not n.self_start_index<=node<=n.self_end_index:continue
                                join=merge_join(lanes,int(lid),int(n.feature_id),e.position,80)
                                if join is None:continue
                                bounds=[b for b in getattr(lane,side+'_boundaries') if b.lane_start_index<=node<=b.lane_end_index]
                                remaining=project(xy[lid],xy[lid][min(len(xy[lid])-1,n.self_end_index)])[0]-s
                                cues.append(dict(source_lane_id=int(lid),target_lane_id=int(n.feature_id),side=side,
                                    join=join,ego_speed_mps=float(e.speed),boundary_types=[int(b.boundary_type) for b in bounds],
                                    adjacent_remaining_m=float(remaining)))
                    if not cues:continue
                    row=dict(scene_id=p.scenario_id,split=split,bucket=bucket,start_frame=frame,
                        source_shard=path.name,record_index=index,raw_sha256=hashlib.sha256(raw).hexdigest(),contexts=cues)
                    try:
                        env=LoggedCandidateProbe().prepare(p,frame)
                        row.update(candidates=describe_candidates(env),neighbor_errors=env.neighbor_errors)
                    except ValueError as exc:row['rejection']=str(exc);errors[str(exc)]+=1
                    name=f'{shard:05d}-{index:05d}.pb';(out/'candidates'/name).write_bytes(raw)
                    row['cached_proto']='candidates/'+name;report['rows'].append(row)
            report['scanned_shards'].append(shard)
            report.update(errors=dict(errors),elapsed_seconds=time.monotonic()-started)
            write(out/'report.json',report, create_parents=False)
            print(shard,report['development_scenes'],'convergence_frames',len(report['rows']),flush=True)
        report['status']='COMPLETE'
    except KeyboardInterrupt:report['status']='INTERRUPTED'
    except Exception as exc:report.update(status='FAILED',error=repr(exc));raise
    finally:
        report.update(errors=dict(errors),elapsed_seconds=time.monotonic()-started,
                      finished_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
        current=selection_source_hashes(ROOT, ROOT/'scripts/dataset/reselect_sac_five_behavior.py');current[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if current!=source:report['status']='INVALIDATED_SOURCE_CHANGED'
        write(out/'report.json',report, create_parents=False)
    return 0 if report['status']=='COMPLETE' else 1

if __name__=='__main__':raise SystemExit(main())
