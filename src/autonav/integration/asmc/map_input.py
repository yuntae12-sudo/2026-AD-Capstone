"""Lossless static lane input for the staged WOMD/ASMC adapter.

This is not a native MGeo/HdLaneMap export: measured boundary polygons,
segment adjacency consumption and lifecycle integration remain separate.
Never replace segment neighbors with one whole-lane destination or infer
connections from spatial proximity.
"""
import hashlib
import math


def _points(points):
    result = [[float(p.x), float(p.y), float(p.z)] for p in points]
    if any(not math.isfinite(v) for point in result for v in point):
        raise ValueError('non-finite static map coordinate')
    return result


def endpoint_nodes(lanes):
    """Translate explicit directed edges to MGeo node equality, or reject loss.

    Input keys and entry/exit IDs are strings. A shared node implies every
    incoming/outgoing pair, so a non-biclique junction cannot use this export.
    """
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    edges = set()
    for lane_id, lane in lanes.items():
        find(('from', lane_id)); find(('to', lane_id))
        for target in lane['successors']:
            if target not in lanes or lane_id not in lanes[target]['predecessors']:
                raise ValueError('missing or nonreciprocal successor')
            edges.add((lane_id, target))
        for previous in lane['predecessors']:
            if previous not in lanes or lane_id not in lanes[previous]['successors']:
                raise ValueError('missing or nonreciprocal predecessor')
    for source, target in sorted(edges):
        parent[find(('to', source))] = find(('from', target))
    groups = {}
    for endpoint in list(parent):
        groups.setdefault(find(endpoint), []).append(endpoint)
    names = {root: 'womd:node:' + ':'.join(min(members))
             for root, members in groups.items()}
    result = {lane: {'from_node_id': names[find(('from', lane))],
                     'to_node_id': names[find(('to', lane))]} for lane in lanes}
    incoming, outgoing = {}, {}
    for lane_id, nodes in result.items():
        incoming.setdefault(nodes['to_node_id'], []).append(lane_id)
        outgoing.setdefault(nodes['from_node_id'], []).append(lane_id)
    implied = {(a, b) for node, sources in incoming.items()
               for a in sources for b in outgoing.get(node, [])}
    if implied != edges:
        raise ValueError('MGeo node equality would invent lane connections')
    return result


def prepare_lane_graph(scenario):
    """Read static map features only; preserve every neighbor's index interval."""
    features = {}
    digest = hashlib.sha256()
    for feature in scenario.map_features:
        if str(feature.id) in features:
            raise ValueError('duplicate map feature ID')
        features[str(feature.id)] = feature
        blob = feature.SerializeToString(deterministic=True)
        digest.update(len(blob).to_bytes(8, 'big')); digest.update(blob)
    lanes, boundaries = {}, {}
    for feature_id, feature in features.items():
        kind = feature.WhichOneof('feature_data')
        if kind in ('road_line', 'road_edge'):
            value = getattr(feature, kind)
            boundaries[feature_id] = dict(kind=kind, type=int(value.type),
                                         points=_points(value.polyline))
        if kind != 'lane':
            continue
        lane = feature.lane
        speed = float(lane.speed_limit_mph)
        if not math.isfinite(speed) or speed < 0:
            raise ValueError('invalid map speed limit')
        entry = dict(id=feature_id, type=int(lane.type),
                     interpolating=bool(lane.interpolating),
                     centerline=_points(lane.polyline),
                     speed_limit_mps=speed * .44704 if speed > 0 else None,
                     predecessors=[str(i) for i in lane.entry_lanes],
                     successors=[str(i) for i in lane.exit_lanes])
        for side in ('left', 'right'):
            entry[side + '_boundaries'] = [dict(
                start_index=int(b.lane_start_index), end_index=int(b.lane_end_index),
                feature_id=str(b.boundary_feature_id), type=int(b.boundary_type))
                for b in getattr(lane, side + '_boundaries')]
            entry[side + '_neighbors'] = [dict(
                feature_id=str(n.feature_id),
                self_start_index=int(n.self_start_index), self_end_index=int(n.self_end_index),
                neighbor_start_index=int(n.neighbor_start_index), neighbor_end_index=int(n.neighbor_end_index),
                boundaries=[dict(start_index=int(b.lane_start_index), end_index=int(b.lane_end_index),
                                 feature_id=str(b.boundary_feature_id), type=int(b.boundary_type))
                            for b in n.boundaries])
                for n in getattr(lane, side + '_neighbors')]
        lanes[feature_id] = entry
    nodes = endpoint_nodes(lanes)
    for lane_id, entry in lanes.items():
        entry.update(nodes[lane_id])
    return dict(scope='STATIC_LANE_INPUT_NOT_NATIVE_PLANNER_MAP',
                scene_id=scenario.scenario_id, static_map_sha256=digest.hexdigest(),
                lanes=lanes, boundaries=boundaries,
                unconverted_feature_ids=[i for i, f in features.items()
                    if f.WhichOneof('feature_data') not in ('lane', 'road_line', 'road_edge')])
