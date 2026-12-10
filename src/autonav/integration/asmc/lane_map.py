"""Explicit WOMD topology and currently observed traffic controls for ASMC."""
import json
from pathlib import Path

import numpy as np

from .map_input import prepare_lane_graph
from .road_map import canonical, digest


def _stations(points):
    if len(points)==0:return np.empty(0,dtype=float)
    p=np.asarray(points,dtype=float)[:,:2]
    if len(p)==1:return np.zeros(1,dtype=float)
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]


def lane_snapshot(scenario, signals):
    graph=prepare_lane_graph(scenario)
    lanes=graph['lanes'];links=[];issues=[]
    for ident,lane in lanes.items():
        stations=_stations(lane['centerline'])
        if len(stations)<2:
            # Retain the source feature and its topology; do not fabricate a
            # second point or a shortcut through this unprojectable lane.
            issues.append(dict(lane=ident,reason='DEGENERATE_LANE_GEOMETRY',points=len(stations)))
        link=dict(idx=ident,from_node_idx=lane['from_node_id'],to_node_idx=lane['to_node_id'],
            points=lane['centerline'],max_speed=(lane['speed_limit_mps'] or 0.)*3.6,
            min_speed=0.,width_start=0.,width_end=0.,ego_lane=-1,
            can_move_left_lane=False,can_move_right_lane=False,womd_segment_adjacency=True)
        for side in ['left','right']:
            intervals=[]
            for neighbor in lane[side+'_neighbors']:
                start,end=neighbor['self_start_index'],neighbor['self_end_index']
                target=neighbor['feature_id']
                if not 0<=start<=end<len(stations) or target not in lanes:
                    raise ValueError('invalid explicit neighbor interval')
                # Crossing permission comes only from a completely observed
                # broken boundary. Keep unresolved semantics in the manifest.
                covered=np.zeros(max(0,end-start),dtype=bool)
                blocked=np.zeros_like(covered)
                for boundary in neighbor['boundaries']:
                    a=max(start,boundary['start_index']);b=min(end,boundary['end_index'])
                    if b>a:
                        covered[a-start:b-start]=True
                        if boundary['type'] not in (1,4,5):blocked[a-start:b-start]=True
                crossable=bool(len(covered) and covered.all() and not blocked.any())
                if not covered.all() or not len(covered):
                    issues.append(dict(lane=ident,side=side,target=target,reason='UNRESOLVED_CROSSING_BOUNDARY',start=start,end=end))
                intervals.append(dict(target=target,start_s=float(stations[start]),end_s=float(stations[end]),
                    crossable=crossable,source_interval=neighbor))
            link['womd_'+side+'_neighbors']=intervals
        links.append(link)
    nodes=[dict(idx=n,on_stop_line=False) for n in sorted({v[k] for v in lanes.values() for k in ['from_node_id','to_node_id']})]
    for signal in signals:
        ident=signal['controlled_lane_id']
        if ident not in lanes:
            raise ValueError('observed signal controls an absent map lane')
        if signal['stop_point_source'] not in ('CURRENT','PREVIOUSLY_OBSERVED'):
            raise ValueError('future signal geometry is not available to the adapter')
        p=np.asarray(lanes[ident]['centerline'],float)[:,:2];q=np.asarray(signal['stop_point'],float)
        if len(p)<2:raise ValueError('controlled lane has no usable geometry')
        stations=_stations(p);delta=np.diff(p,axis=0);length=np.linalg.norm(delta,axis=1)
        if np.any(length<=0):raise ValueError('degenerate controlled lane')
        t=np.sum((q-p[:-1])*delta,axis=1)/length**2
        distance=np.linalg.norm(p[:-1]+np.clip(t,0,1)[:,None]*delta-q,axis=1)
        i=int(np.argmin(distance));fraction=float(np.clip(t[i],0,1))
        # Retain a real control before/after the lane endpoint along that
        # endpoint's tangent. No graph edge or signal position is fabricated.
        if (i==0 and t[i]<0) or (i==len(delta)-1 and t[i]>1):fraction=float(t[i])
        nodes.append(dict(idx='womd:signal_node:'+ident,on_stop_line=True,
            traffic_light_id=signal['traffic_light_id'],point=signal['stop_point'],
            womd_controlled_link_id=ident,womd_controlled_link_s=float(stations[i]+fraction*length[i]),
            source=signal['stop_point_source']))
    metadata=dict(schema_version='autonav.womd_lanes/v1',scene_id=graph['scene_id'],
                  static_map_sha256=graph['static_map_sha256'])
    return dict(**metadata,links=links),dict(**metadata,nodes=nodes),dict(
        unsupported=issues,source_graph=graph,signal_geometry_source='OBSERVED_ONLY')


def write_lane_snapshot(directory,scenario,signals):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    links,nodes,audit=lane_snapshot(scenario,signals)
    for name,data in [('links.json',links),('nodes.json',nodes)]:
        payload=canonical(data);(directory/name).write_bytes(payload)
        audit[name+'_sha256']=digest(payload)
    (directory/'lane-input-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit
