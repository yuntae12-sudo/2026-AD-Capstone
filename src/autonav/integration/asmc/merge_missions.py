"""Native merge inputs from explicit WOMD topology and measured polygons.

Missing geometry is reported, never filled with nominal lane width. K-City
mission IDs and stations are not used. This is a map/domain adapter, not a
replacement gap-selection or trajectory algorithm.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon,LineString
from shapely.ops import unary_union

from autonav.scenarios.road_geometry import arc, box, project, sample
from .road_map import canonical, digest, verify_road_snapshot


def _coflow(lanes,first,second):
    a=np.asarray(lanes[first]['centerline'])[:,:2]
    b=np.asarray(lanes[second]['centerline'])[:,:2]
    if min(len(a),len(b))<2:return False
    u=a[-1]-a[-2];v=b[-1]-b[-2];norm=np.linalg.norm(u)*np.linalg.norm(v)
    return bool(norm>0 and u@v/norm>=.5)


def prepare_merge_inputs(graph, road, reference, route_ids, *, length, width, completion_progress, reference_stations=None):
    lanes = graph['lanes']; groups = defaultdict(list)
    for section in road['sections']:
        groups[section['lane_id']].append(section)
    exported = {}; omitted = {}; partial = {}; areas = []
    connections=road.get('explicit_endpoint_connections',[])
    shared_joins=[]
    for ident, sections in groups.items():
        polygons = []
        for section in sections:
            polygon = Polygon(section.get('canonical_polygon',np.r_[section['left'],section['right'][::-1]]))
            polygons.append(polygon)
            areas.append(dict(id=f'area:{ident}:{section["first_index"]}',
                              polygon=list(map(list,polygon.exterior.coords)),validity='validated'))
        for join in connections:
            if join['source_lane_id']==ident:
                polygons.append(Polygon(join['polygon']))
                areas.append(dict(id=f'join:{ident}:{join["target_lane_id"]}',polygon=join['polygon'],validity='validated'))
            else:
                other,joint=join['source_lane_id'],join['target_lane_id']
                # A measured convergence connector belongs to both explicit
                # coflow approaches to the same successor. Keeping it only
                # under one incoming lane created a classification gap inside
                # unchanged drivable pavement. Never add the other lane body
                # or create geometry by padding/snapping.
                if (other in lanes and joint in lanes and joint in lanes[ident]['successors']
                        and ident in lanes[joint]['predecessors']
                        and other in lanes[joint]['predecessors']
                        and joint in lanes[other]['successors'] and _coflow(lanes,ident,other)):
                    polygons.append(Polygon(join['polygon']))
                    shared_joins.append(dict(lane_id=ident,connector_source=other,successor=joint))
        polygon = unary_union(polygons)
        indices = {i for s in sections for i in range(s['first_index'],s['end_index_exclusive'])}
        center = np.asarray(lanes[ident]['centerline'])[:,:2]
        if len(center)<2:
            omitted[ident]='MISSING_CENTERLINE';continue
        if indices != set(range(len(center))):
            partial[ident]='INCOMPLETE_MEASURED_LANE_BOUNDARIES'
        if polygon.geom_type!='Polygon' or not polygon.is_valid or polygon.interiors:
            omitted[ident]='NON_SIMPLE_MEASURED_LANE_REGION';continue
        # Native lane references certify every point, including the unused
        # upstream prefix. Export the observed, bounded centerline interval;
        # retain the full raw centerline separately in source_graph.
        center=center[min(indices):max(indices)+1]
        if len(center)<2:omitted[ident]='MISSING_BOUNDED_CENTERLINE';continue
        exported[ident]=dict(id='lane:'+ident,link_id=ident,left_adjacent_lane_id='',right_adjacent_lane_id='',
            predecessor_lane_ids=[],successor_lane_ids=[],centerline=center.tolist(),
            polygon=list(map(list,polygon.exterior.coords)),
            lane_type='driving' if lanes[ident]['type'] in (1,2) else 'unknown',direction='forward')
    for ident, lane in exported.items():
        for source, destination in [('predecessors','predecessor_lane_ids'),('successors','successor_lane_ids')]:
            lane[destination]=['lane:'+i for i in lanes[ident][source] if i in exported]
        # Whole-lane adjacency is emitted only when the measured reciprocal
        # interval covers both complete lanes. Partial intervals stay explicit
        # in the separate behavior map; they never become global adjacency.
        for side, opposite in [('left','right'),('right','left')]:
            for n in lanes[ident][side+'_neighbors']:
                other=n['feature_id']
                if (other in exported and n['self_start_index']==0 and n['self_end_index']==len(lane['centerline'])-1
                    and n['neighbor_start_index']==0 and n['neighbor_end_index']==len(exported[other]['centerline'])-1):
                    reverse=lanes[other][opposite+'_neighbors']
                    if any(r['feature_id']==ident and r['self_start_index']==0 and
                           r['self_end_index']==len(exported[other]['centerline'])-1 and
                           r['neighbor_start_index']==0 and r['neighbor_end_index']==len(lane['centerline'])-1 for r in reverse):
                        lane[side+'_adjacent_lane_id']='lane:'+other
    road_region=unary_union([Polygon(a['polygon']) for a in areas])
    for ident,lane in exported.items():
        next_ids=[i for i in lanes[ident]['successors'] if i in exported]
        if len(next_ids)!=1:continue
        following=exported[next_ids[0]]
        endpoint=np.asarray(lane['centerline'][-1]);joined=np.asarray(following['centerline'][0])
        gap=np.linalg.norm(endpoint-joined)
        # A recorded point from the explicit unique successor can close a
        # discretization gap only inside measured drivable space. No snapping,
        # nominal-width buffer or inferred spatial topology is introduced.
        if 1e-6<gap<=1. and road_region.covers(LineString([endpoint,joined])):
            lane['centerline'].append(joined.tolist())
    unavailable_edges=[]
    for ident,lane in exported.items():
        for target in list(lane['successor_lane_ids']):
            following=exported[target.removeprefix('lane:')]
            if np.linalg.norm(np.asarray(lane['centerline'][-1])-following['centerline'][0])>.05:
                lane['successor_lane_ids'].remove(target)
                if lane['id'] in following['predecessor_lane_ids']:following['predecessor_lane_ids'].remove(lane['id'])
                unavailable_edges.append([lane['id'],target])
    product=dict(frame_id='map',map_id='womd:'+graph['scene_id'],build_id='womd-measured-topology',
        reviewed_geometry_sha256=graph['static_map_sha256'],
        sources=dict(current_link_set=dict(sha256=graph['static_map_sha256'])),
        lanes=list(exported.values()),drivable_areas=areas)
    zones=[];unavailable=[];ref=np.asarray(reference);arcs=arc(ref)
    stations=arcs if reference_stations is None else np.asarray(reference_stations)
    if len(stations)!=len(ref) or np.any(np.diff(stations)<=0):raise ValueError('ordered reference stations required')
    def native_station(point):return float(np.interp(project(ref,point)[0],arcs,stations))
    def native_points(values):return sample(ref,np.interp(values,stations,arcs))
    ref_length=stations[-1]
    for source,joint in zip(route_ids,route_ids[1:]):
        incoming=lanes[joint]['predecessors'];others=[i for i in incoming if i!=source]
        if not others:continue
        audit=dict(source_link=source,joint_lane=joint,other_incoming=others)
        def reject(reason):unavailable.append(dict(audit,reason=reason))
        if len(others)!=1:reject('AMBIGUOUS_MERGE_INCOMING_PATH');continue
        target=others[0]
        # A crossing intersection with a shared downstream link is not a
        # coflow merge. Use native heading alignment on measured tangents.
        a=np.asarray(lanes[source]['centerline'])[:,:2];b=np.asarray(lanes[target]['centerline'])[:,:2]
        if min(len(a),len(b))<2:reject('MISSING_MERGE_TANGENT');continue
        u=a[-1]-a[-2];v=b[-1]-b[-2]
        norm=np.linalg.norm(u)*np.linalg.norm(v)
        if norm==0 or u@v/norm<.5:reject('NON_COFLOW_JUNCTION');continue
        # Native handover uses the LAST target lane as its common return
        # reference. That is the actual shared successor, not an arbitrary
        # short final fragment of the longer mission route. The immutable
        # mission core retains all downstream route links after handover.
        if joint not in exported:reject('MERGE_JOINT_GEOMETRY_UNAVAILABLE');continue
        target_ids=[target,joint]
        if any(i not in exported for i in [source]+target_ids):reject('MERGE_LANE_GEOMETRY_UNAVAILABLE');continue
        if any(np.linalg.norm(np.asarray(exported[x]['centerline'])[-1]-
                              np.asarray(exported[y]['centerline'])[0])>.05 for x,y in zip(target_ids,target_ids[1:])):
            reject('TARGET_PATH_ENDPOINT_GAP');continue
        region=unary_union([Polygon(exported[i]['polygon']) for i in target_ids])
        start=native_station(a[0])
        source_region=Polygon(exported[source]['polygon'])
        joint_s=native_station(np.asarray(lanes[joint]['centerline'])[0,:2])
        source_stations=[]
        for station in np.arange(start,joint_s,.25):
            p,q=native_points([station,station+.01]);yaw=np.arctan2(*(q-p)[::-1])
            if source_region.covers(Polygon(box(p,yaw,length,width))):source_stations.append(float(station))
        if not source_stations:reject('NO_MEASURED_SOURCE_FOOTPRINT');continue
        start=source_stations[0]
        completion=None
        for station in np.arange(joint_s+completion_progress,ref_length,.25):
            p,q=native_points([station,station+.01]);yaw=np.arctan2(*(q-p)[::-1])
            if region.covers(Polygon(box(p,yaw,length,width))):completion=float(station);break
        if completion is None:reject('NO_MEASURED_COMPLETION_FOOTPRINT');continue
        if zones and start<=zones[-1]['completion_s']:reject('OVERLAPPING_NATIVE_MERGE_ZONES');continue
        zones.append(dict(name=f'womd:{source}:{joint}',source_link=source,
            target_lanes=['lane:'+i for i in target_ids],start_s=float(start),completion_s=completion,
            checkpoints=[dict(conflict_s=float(joint_s),clear_s=completion)]))
    product['adapter_product_sha256']=digest(canonical(product))
    return product,zones,dict(omitted_lanes=omitted,partial_lane_geometry=partial,unavailable_centerline_edges=unavailable_edges,unavailable_merges=unavailable,
        supported_zones=len(zones),shared_convergence_joins=shared_joins,
        input_policy='EXPLICIT_RECIPROCAL_TOPOLOGY_MEASURED_POLYGONS')


def write_merge_inputs(directory, graph, reference, route_ids, **body):
    """Add the native lane layer to a fresh, verified episode map bundle.

    Keep the raster bytes and exact union of measured polygons unchanged.
    The sections represent holes by absent regions, avoiding the legacy lane
    loader's inability to read explicit inner rings.
    """
    directory=Path(directory)
    road=verify_road_snapshot(directory)
    product,zones,audit=prepare_merge_inputs(graph,road,reference,route_ids,**body)
    original=unary_union([Polygon(a['polygon'],a.get('holes',[])) for a in road['drivable_areas']])
    converted=unary_union([Polygon(a['polygon']) for a in product['drivable_areas']])
    if original.symmetric_difference(converted).area>1e-9:
        raise ValueError('native merge export changed the measured road')
    lines=json.loads((directory/'lines.json').read_bytes())
    lines.update(sources=product['sources'],frame=dict(frame_id='map'))
    unavailable_markings=[]
    for feature in lines['features']:
        enough=len(feature['geometry']['coordinates'])>=2
        feature['attributes']['selection_role']='primary' if enough else 'point_only_unavailable'
        if not enough:unavailable_markings.append(feature['id'])
    audit['point_only_marking_ids']=unavailable_markings
    lines_bytes=canonical(lines)
    road.pop('product_sha256')
    road.update({key:value for key,value in product.items() if key!='adapter_product_sha256'})
    road['lines_sha256']=digest(lines_bytes)
    road['product_sha256']=digest(canonical(road))
    grid=(directory/'drivable_grid.rle').read_bytes().split(b'\n',1)[1]
    header=f'# asmc.drivable_grid/v1 {road["product_sha256"]} {road["grid"]["sha256"]}\n'.encode()
    (directory/'drivable.json').write_bytes(canonical(road))
    (directory/'lines.json').write_bytes(lines_bytes)
    (directory/'drivable_grid.rle').write_bytes(header+grid)
    verify_road_snapshot(directory)
    return road,zones,audit
