"""Recorded map/body adaptation for native ASMC development diagnostics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .lane_map import write_lane_snapshot
from .road_map import write_road_snapshot
from .scene_input import from_environment
from .merge_missions import write_merge_inputs


def flatten_parameters(value,prefix=''):
    result={}
    for name,item in value.items():
        key=prefix+str(name)
        # This parameter is consumed as a typed XML-RPC dictionary.
        if isinstance(item,dict) and key!='normal_cruise/link_speed_caps_kph':
            result.update(flatten_parameters(item,key+'/'))
        else:result[key]=item
    return result


def connected_reference(route,graph):
    """Extend only along unique, explicitly connected measured centerlines.

    The evaluation destination stays fixed. ASMC's eight-second collision
    prediction must not turn the end of a shorter evaluation mission into a
    stationary ego obstacle. Never choose at a fork or invent missing geometry.
    """
    ids=[str(i) for i in route.lane_ids]
    points=np.asarray(route.center,dtype=float).copy()
    reason='NO_SUCCESSOR'
    # A mission may end inside its final lane. Preserve the known tail of that
    # lane before considering successor topology; do not skip measured points.
    final=np.asarray(graph[ids[-1]]['centerline'],float)[:,:2]
    matches=np.flatnonzero(np.linalg.norm(final-points[-1],axis=1)<=1e-6)
    if len(matches)==1:
        points=np.concatenate([points,final[int(matches[0])+1:]],axis=0)
    while True:
        following=graph[ids[-1]]['successors']
        if len(following)!=1:
            reason='FORK' if following else 'NO_SUCCESSOR';break
        ident=following[0]
        if ident in ids:
            reason='VISITED_LANE';break
        segment=np.asarray(graph[ident]['centerline'],float)[:,:2]
        if len(segment)<2 or np.linalg.norm(points[-1]-segment[0])>1e-6:
            reason='UNRESOLVED_ENDPOINT_GAP';break
        points=np.concatenate([points,segment[1:]],axis=0);ids.append(ident)
    return points,ids,reason


def prepare_episode(environment,directory,workspace):
    directory=Path(directory).resolve();workspace=Path(workspace).resolve()
    directory.mkdir(parents=True,exist_ok=False)
    base=workspace/'upstream/src/asmc_planner'
    observation=from_environment(environment)
    (directory/'initial-observation.json').write_text(json.dumps(observation,indent=2)+'\n')
    lane_audit=write_lane_snapshot(directory,environment._scenario,observation['signals'])
    reference,route_ids,reference_end=connected_reference(environment.route,lane_audit['source_graph']['lanes'])
    road=write_road_snapshot(directory/'road',environment._scenario,environment.ego.width,
                             connected_endpoints=True)
    road,zones,merge_audit=write_merge_inputs(directory/'road',lane_audit['source_graph'],reference,route_ids,
        length=environment.ego.length,width=environment.ego.width,
        completion_progress=environment.settings['merge_completion_progress_m'])
    native=yaml.safe_load((base/'config/frenet/params.yaml').read_text())
    body=native['planner']['vehicle_shape']
    body.update(length=environment.ego.length,width=environment.ego.width,
                rear_overhang=environment.ego.length/2,
                road_outer_width=environment.ego.width+2*body['boundary_reserve_each_side_m'])
    native['planner']['avoid']['rear_overhang']=environment.ego.length/2
    native['planner']['visualization']['enabled']=False
    native['waypoint_file']=str(directory/'route.txt')
    native['avoid_hd_map']['directory']=str(directory/'road')
    # K-City mission IDs/stations are not WOMD evidence. Explicitly mark this
    # diagnostic's missing mission adapters; never run those IDs on another map.
    native['roundabout_merge']['enabled']=False
    native['planner']['highway_merge']['enabled']=False
    highway=native['planner']['highway_merge']
    highway.update(enabled=bool(zones),zones=zones,traffic_lane_keeping=False,speed_cap_mps=15.)
    highway['lane_change'].update(enabled=False,lanes=[])
    np.savetxt(directory/'route.txt',reference,fmt='%.17g')
    if zones:
        # Native smoothing/resampling owns its station origin. Raw WOMD arc
        # lengths cannot be used as native mission stations.
        from .planning import NativePlanningRuntime
        highway['enabled']=False
        (directory/'params.yaml').write_text(yaml.safe_dump(native,sort_keys=False))
        with NativePlanningRuntime(workspace/'full-native/libplanning_bridge.so',
                dict(planner_configuration=str(directory/'params.yaml'))) as probe:
            geometry=probe.reference_geometry()
        (directory/'native-reference.json').write_text(json.dumps(geometry,indent=2)+'\n')
        points=np.asarray(geometry['points'])
        road,zones,merge_audit=write_merge_inputs(directory/'road',lane_audit['source_graph'],points[:,1:3],route_ids,
            length=environment.ego.length,width=environment.ego.width,
            completion_progress=environment.settings['merge_completion_progress_m'],reference_stations=points[:,0])
        highway.update(enabled=bool(zones),zones=zones)
    (directory/'params.yaml').write_text(yaml.safe_dump(native,sort_keys=False))
    (directory/'route.yaml').write_text(yaml.safe_dump(dict(route=dict(links=route_ids))))
    original=(base/'config/behavior/behavior_params.yaml').read_text().replace('$(find asmc_planner)',str(base))
    params=flatten_parameters(yaml.safe_load(original))
    params.update({'interface_version':'v2','objects/input_type':'detected',
        'vehicle/length':environment.ego.length,'vehicle/width':environment.ego.width,
        'vehicle/rear_overhang':environment.ego.length/2,'map/link_set_path':str(directory/'links.json'),
        'map/node_set_path':str(directory/'nodes.json'),'route/route_links_path':str(directory/'route.yaml'),
        'traffic_light/use_mock':False,'roundabout_merge/enabled':False,
        'maximum_speed_kph':54.,
        'dynamic_behavior/route_links':route_ids,
        'dynamic_behavior/section_speed_limit_kph':54.,
        'highway_merge_enabled':bool(zones),
        'stop/target_offset_m':environment.ego.length/2+environment.settings['stop_line_margin_m']-native['planner']['stop']['stop_buffer']})
    result=dict(planner_configuration=str(directory/'params.yaml'),behavior_parameters=params)
    (directory/'runtime.json').write_text(json.dumps(result,indent=2)+'\n')
    audit=dict(scope='NATIVE_ASMC_WOMD_ADAPTER_DEVELOPMENT_NOT_QUALIFIED_BASELINE',
        source_parameter_sha256={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [base/'config/frenet/params.yaml',base/'config/behavior/behavior_params.yaml']},
        common_world=dict(reference_point='BOX_CENTER',dt=.1,pd_longitudinal_kp=environment.longitudinal_kp,
                          maximum_requested_speed_mps=15.,goal_world=np.asarray(environment.mission_goal).tolist()),
        native_rates=dict(behavior_hz=10,planning_hz=20),signal_geometry='INITIAL_CURRENT_OR_PAST_OBSERVATIONS_ONLY',
        reference_lane_ids=route_ids,reference_end_reason=reference_end,
        reference_extension='UNIQUE_EXPLICIT_EDGES_EXACT_MEASURED_ENDPOINTS',
        womd_extensions=['OBSERVED_MOTION_HISTORY','ROUTE_SCOPED_DYNAMIC_POLICY','COMMON_ROAD_CONTROL_STOP_AND_RELEASE',
                         'EXPLICIT_TOPOLOGY_MERGE_ZONES'],
        merge_input=merge_audit,merge_zones=zones,
        blockers=['NATIVE_WOMD_MERGE_EXECUTION_UNVERIFIED','REACTIVE_REAR_TARGET_LANE_ADAPTATION_UNVERIFIED'],
        lane_input_issues=lane_audit['unsupported'],
        road_product_sha256=road['product_sha256'],unsupported_markings=road['unsupported_marking_ids'])
    (directory/'adaptation.json').write_text(json.dumps(audit,indent=2)+'\n')
    return result,audit
