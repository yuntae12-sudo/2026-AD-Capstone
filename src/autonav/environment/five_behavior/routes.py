"""Five-behavior map support without invented lane widths or missing road fill.

Legacy long routes are tried first. A bounded mapped prefix is usable when the
next lane has no unambiguous corridor. Its destination is explicit and shorter;
this does not certify traversal of an unmapped intersection after a STOP.
"""
import numpy as np
from dataclasses import replace
from functools import lru_cache
from shapely.geometry import Polygon
from autonav.scenarios.vendor.waymo_open_dataset.protos import map_pb2

from autonav.environment.womd_control.geometry import Route, ResetRejected, _clean, _cross, arc, box, build_route, project, sample, wrap


def mapped_sections(lane, features, width, *, connected_endpoints=False):
    """Split missing/conflicting boundary samples instead of rejecting all of a lane.

    Conflicting samples stay invalid; no interpolation across their gaps.
    """
    ids={int(b.boundary_feature_id) for side in ('left','right') for b in getattr(lane,side+'_boundaries')}
    blobs=tuple(features[i].SerializeToString() for i in sorted(ids) if i in features)
    return _mapped_sections_cached(lane.SerializeToString(),blobs,float(width),connected_endpoints)


@lru_cache(maxsize=256)
def _mapped_sections_cached(lane_bytes,feature_bytes,width,connected_endpoints=False):
    # Content keys, not object identity: edited protobufs cannot reuse stale maps.
    lane=map_pb2.LaneCenter.FromString(lane_bytes)
    features={int(f.id):f for raw in feature_bytes for f in [map_pb2.MapFeature.FromString(raw)]}
    center=_clean([(p.x,p.y) for p in lane.polyline])
    if len(center)!=len(lane.polyline):raise ResetRejected('DEGENERATE_LANE_CENTER')
    sides=[]
    for side in ('left','right'):
        points=np.full_like(center,np.nan);conflict=np.zeros(len(center),bool)
        unavailable=np.zeros(len(center),bool)
        entries=[[] for _ in center] if connected_endpoints else None
        for b in getattr(lane,side+'_boundaries'):
            start,end=int(b.lane_start_index),int(b.lane_end_index)
            if not 0<=start<=end<len(center):raise ResetRejected('INVALID_BOUNDARY_INDEX')
            f=features.get(int(b.boundary_feature_id))
            if f is None or f.WhichOneof('feature_data') not in ('road_line','road_edge'):
                conflict[start:end+1]=True;unavailable[start:end+1]=True;continue
            line=_clean([(p.x,p.y) for p in getattr(f,f.WhichOneof('feature_data')).polyline])
            for i in range(start,end+1):
                point=project(line,center[i])[1]
                if entries is not None:entries[i].append((start,end,line))
                if np.isfinite(points[i]).all() and np.linalg.norm(points[i]-point)>.25:
                    conflict[i]=True
                points[i]=point
        if entries is not None:
            from autonav.environment.five_behavior.boundary_projection import connected_boundary_projection
            # Resolve after collecting every entry. A third feature or an
            # unavailable boundary must not disappear due to iteration order.
            for i in np.flatnonzero(conflict & ~unavailable):
                resolved=connected_boundary_projection(center[i],i,entries[i])
                if resolved is not None:points[i]=resolved;conflict[i]=False
        points[conflict]=np.nan
        sides.append(points)
    left,right=sides;tangent=np.gradient(center,axis=0)
    valid=(np.isfinite(left).all(axis=1)&np.isfinite(right).all(axis=1)
           &(_cross(tangent,left-center)>0)&(_cross(tangent,right-center)<0)
           &(np.linalg.norm(left-right,axis=1)>=width+.2))
    starts=np.flatnonzero(valid&~np.r_[False,valid[:-1]])
    ends=np.flatnonzero(valid&~np.r_[valid[1:],False])+1
    result=[]
    for start,end in zip(starts,ends):
        if end-start<2:continue
        ids={int(b.boundary_feature_id) for side in ('left','right') for b in getattr(lane,side+'_boundaries')
             if b.lane_start_index<end and b.lane_end_index>=start}
        result.append((center[start:end],left[start:end],right[start:end],tuple(sorted(ids)),int(start),int(end)))
    for part in result:
        for values in part[:3]:values.setflags(write=False)
    return tuple(result)


def _mission_destination(route, ego, goal_world):
    if goal_world is not None:
        route=replace(route,goal_s=project(route.center,np.asarray(goal_world))[0])
    goal=sample(route.center,route.goal_s);t=project(route.center,goal)[2]
    if not route.contains(goal,np.arctan2(t[1],t[0]),ego.length,ego.width,.1):
        raise ResetRejected('MAPPED_PREFIX_GOAL_OUTSIDE_CORRIDOR')
    return route


def mapped_route(scenario,ego,frame,start_lane_id=None,goal_world=None,*,connected_endpoints=False):
    try:
        full=build_route(scenario,ego,frame,extended=True,start_lane_id=start_lane_id)
    except ResetRejected as original:
        original_reason=str(original)
    else:
        return full if goal_world is None else _mission_destination(full,ego,goal_world)
    features={int(f.id):f for f in scenario.map_features}
    lanes={i:f.lane for i,f in features.items() if f.HasField('lane') and len(f.lane.polyline)>=2}
    valid=[]
    for lid,lane in lanes.items():
        if start_lane_id is not None and lid!=start_lane_id:continue
        try:
            xy=_clean([(p.x,p.y) for p in lane.polyline]);_,near,tangent=project(xy,ego.position)
            if np.linalg.norm(near-ego.position)>8 or abs(wrap(np.arctan2(tangent[1],tangent[0])-ego.yaw))>np.pi/6:continue
            for part in mapped_sections(lane,features,ego.width,connected_endpoints=connected_endpoints):
                poly=Polygon(np.r_[part[1],part[2][::-1]])
                if not poly.is_valid:continue
                s,nearest,t=project(part[0],ego.position)
                # A target may be laterally offset but must be in this finite segment.
                inside_range=(s>0 or np.dot(ego.position-nearest,t)>=-1e-6) and (
                    s<arc(part[0])[-1] or np.dot(ego.position-nearest,t)<=1e-6)
                if (start_lane_id is None and poly.covers(Polygon(box(ego.position,ego.yaw,ego.length,ego.width,.1)))) or (start_lane_id is not None and inside_range):
                    valid.append((lid,part))
        except ResetRejected:continue
    if len(valid)!=1:
        raise ResetRejected(original_reason+';MAPPED_PREFIX_START_'+('AMBIGUOUS' if len(valid)>1 else 'MISSING'))
    lid,part=valid[0];centers=[];lefts=[];rights=[];speeds=[];ids=[];bounds=[]
    start_s=goal_s=None;end_reason='UNKNOWN'
    while True:
        lane=lanes[lid]
        # Interpolating means a connector, not necessarily an intersection. Admit
        # only fully mapped unbranched connectors; missing surfaces remain absent.
        if lane.interpolating and (len(lane.entry_lanes)!=1 or len(lane.exit_lanes)!=1):
            end_reason='UNSUPPORTED_CONNECTOR_BRANCH';break
        speed=float(lane.speed_limit_mph)*.44704
        if not np.isfinite(speed) or speed<=0:
            end_reason='UNKNOWN_SPEED_LIMIT';break
        xy,l,r,bids,first,last=part
        if centers:
            if max(np.linalg.norm(centers[-1]-xy[0]),np.linalg.norm(lefts[-1]-l[0]),np.linalg.norm(rights[-1]-r[0]))>1:
                end_reason='DISCONNECTED_CORRIDOR';break
            if np.linalg.norm(centers[-1]-xy[0])<1e-6:xy,l,r=xy[1:],l[1:],r[1:]
        if not len(xy):end_reason='EMPTY_CONNECTED_SECTION';break
        combined=np.r_[np.asarray(lefts+l.tolist()),np.asarray(rights+r.tolist())[::-1]]
        if not Polygon(combined).is_valid:end_reason='SELF_INTERSECTING_CORRIDOR';break
        centers.extend(xy);lefts.extend(l);rights.extend(r);speeds.extend([speed]*len(xy));ids.append(lid);bounds.extend(bids)
        if start_s is None:
            start_s=project(np.asarray(centers),ego.position)[0]
            goal_s=start_s+float(np.clip(min(speed,10.)*8,30,80))
        if arc(np.asarray(centers))[-1]>=goal_s+45+ego.length:
            end_reason='FULL_LOOKAHEAD';break
        if last<len(lane.polyline):end_reason='BOUNDARY_COVERAGE_END';break
        if len(lane.exit_lanes)!=1:end_reason='NO_UNIQUE_SUCCESSOR';break
        successor=int(lane.exit_lanes[0])
        if successor in ids or successor not in lanes:end_reason='INVALID_ROUTE_TOPOLOGY';break
        try:
            parts=mapped_sections(lanes[successor],features,ego.width,connected_endpoints=connected_endpoints)
        except ResetRejected as exc:end_reason=str(exc);break
        matches=[p for p in parts if max(np.linalg.norm(centers[-1]-p[0][0]),
            np.linalg.norm(lefts[-1]-p[1][0]),np.linalg.norm(rights[-1]-p[2][0]))<=1]
        if len(matches)!=1:end_reason='SUCCESSOR_CORRIDOR_MISSING_OR_AMBIGUOUS';break
        lid,part=successor,matches[0]
    if len(centers)<2:raise ResetRejected(original_reason+';EMPTY_MAPPED_PREFIX')
    center=np.asarray(centers);left=np.asarray(lefts);right=np.asarray(rights);length=arc(center)[-1]
    # Do not invent the original 80m destination beyond the available map.
    goal_s=min(goal_s,length-ego.length/2-.2)
    if goal_s-start_s<30:
        raise ResetRejected(original_reason+';MAPPED_PREFIX_TOO_SHORT:'+end_reason)
    route=Route(f'route:{scenario.scenario_id}:{ids[0]}:mapped-prefix',tuple(ids),center,left,right,
                np.r_[left,right[::-1]],np.asarray(speeds),start_s,goal_s,tuple(sorted(set(bounds))))
    # Neighbor routes inherit the mission destination. Validate that destination,
    # not a temporary endpoint which the caller would immediately replace.
    return _mission_destination(route,ego,goal_world)


def control_lane_ids(scenario, route, stop_sign_lanes=None):
    """Include controls on an immediate successor at the mapped route endpoint.

    WOMD often attaches a stop sign/light to the connector entered after stopping.
    This association does not add that connector to the drivable polygon.
    """
    lanes={int(f.id):f.lane for f in scenario.map_features if f.HasField('lane')}
    routes=(route.source,route.target) if hasattr(route,'source') else (route,)
    result=set(route.lane_ids)
    for part in routes:
        lid=part.lane_ids[-1];lane=lanes[lid]
        if len(lane.exit_lanes)!=1:
            # A sign controlling every exit applies before a turn is chosen.
            # Direction-specific traffic lights do not inherit this exception.
            if not lane.exit_lanes or stop_sign_lanes is None or not set(lane.exit_lanes).issubset(stop_sign_lanes):continue
        # A partial section ending mid-lane must not inherit distant controls.
        end=np.array([lane.polyline[-1].x,lane.polyline[-1].y])
        if np.linalg.norm(end-part.center[-1])>1:continue
        for successor in lane.exit_lanes:
            other=lanes.get(int(successor))
            if other is None or lid not in other.entry_lanes or not other.polyline:continue
            start=np.array([other.polyline[0].x,other.polyline[0].y])
            if np.linalg.norm(end-start)<=1:result.add(int(successor))
    return result


def merge_join(lanes,source_id,target_id,position,lookahead):
    """Follow connected, unbranched map segments to a physically shared successor.

    A downstream intersection with absent boundaries does not become drivable;
    the separate corridor builder and swept checker still decide usable space.
    """
    def chain(start):
        nodes={};previous=None;distance=0.;lid=start
        for depth in range(16):
            if lid not in lanes or lid in nodes:break
            lane=lanes[lid]
            if len(lane.polyline)<2:break
            xy=np.array([(p.x,p.y) for p in lane.polyline])
            if depth==0:distance=-project(xy,position)[0]
            nodes[lid]=(distance,previous)
            distance+=float(arc(xy)[-1])
            if distance>lookahead or len(lane.exit_lanes)!=1:break
            nxt=int(lane.exit_lanes[0]);successor=lanes.get(nxt)
            if successor is None or not len(successor.polyline) or lid not in successor.entry_lanes:break
            point=np.array([successor.polyline[0].x,successor.polyline[0].y])
            if np.linalg.norm(xy[-1]-point)>1:break
            previous,lid=lid,nxt
        return nodes
    source,target=chain(source_id),chain(target_id)
    for joint in source.keys()&target.keys():
        ds,ps=source[joint];dt,pt=target[joint]
        if (0<=ds<=lookahead and 0<=dt<=lookahead and ps is not None and pt is not None
                and ps!=pt and {ps,pt}.issubset(lanes[joint].entry_lanes)):
            return dict(lane_id=joint,source_distance_m=ds,target_distance_m=dt)
    return None
