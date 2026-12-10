"""WOMD road data for the native ASMC raster reader.

Raster cells are admitted only when their entire area is covered by the common
mapped road. Missing boundary intervals and holes remain unavailable. This is
data conversion, not a replacement for ASMC trajectory collision checks.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from autonav.environment.five_behavior.routes import mapped_sections
from autonav.scenarios.road_geometry import ResetRejected
from autonav.environment.five_behavior.geometry import _shared_nodes,_canonical_side

RESOLUTION = .2  # Original ASMC road raster resolution.
SCHEMA = 'autonav.womd_road/v1'


def mapped_connections(scenario, sections):
    """Exact endpoint joins already admitted by the common mapped route.

    Only unique explicit successors and <=1m center/left/right endpoint gaps
    qualify, matching five_behavior.routes. Interior missing intervals remain
    absent. The polygon uses the four measured boundary endpoints.
    """
    lanes={str(f.id):f.lane for f in scenario.map_features if f.HasField('lane')}
    joins=[]
    for part in sections:
        lane=lanes[part['lane_id']]
        if part['end_index_exclusive']!=len(lane.polyline) or len(lane.exit_lanes)!=1:continue
        target=str(lane.exit_lanes[0])
        if target not in lanes or int(part['lane_id']) not in lanes[target].entry_lanes:continue
        choices=[other for other in sections if other['lane_id']==target and
                 max(np.linalg.norm(np.asarray(part[key][-1])-other[key][0]) for key in ('center','left','right'))<=1.]
        if len(choices)!=1:continue
        other=choices[0]
        combined=Polygon(np.r_[part['left']+other['left'],(part['right']+other['right'])[::-1]])
        polygon=Polygon([part['left'][-1],other['left'][0],other['right'][0],part['right'][-1]])
        if not combined.is_valid or not polygon.is_valid or polygon.area<=1e-12:continue
        joins.append(dict(source_lane_id=part['lane_id'],target_lane_id=target,
                          polygon=list(map(list,polygon.exterior.coords))))
    return joins


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def mapped_road(scenario, ego_width, *, connected_endpoints):
    features = {int(f.id): f for f in scenario.map_features}
    parts, omitted, sections = [], {}, []
    for lane_id, feature in features.items():
        if not feature.HasField('lane'):
            continue
        try:
            mapped = mapped_sections(feature.lane, features, ego_width,
                                     connected_endpoints=connected_endpoints)
        except ResetRejected as error:
            omitted[str(lane_id)] = str(error)
            continue
        if not mapped:
            omitted[str(lane_id)] = 'NO_UNAMBIGUOUS_BOUNDARIES'
        for center, left, right, boundaries, first, end in mapped:
            polygon = Polygon(np.r_[left, right[::-1]])
            if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
                omitted[f'{lane_id}:{first}:{end}'] = 'INVALID_POLYGON'
                continue
            parts.append(polygon)
            sections.append(dict(lane_id=str(lane_id), first_index=first,
                end_index_exclusive=end, center=center.tolist(), left=left.tolist(),
                right=right.tolist(), boundary_ids=list(boundaries)))
    if not parts:
        raise ValueError('no measured mapped road')
    # Different lane sampling grids must not turn one identified curved
    # boundary into two chords with a fictitious gap between them. Reuse the
    # common lane-change corridor's exact raw-vertex restoration.
    users={}
    for section in sections:
        for ident in section['boundary_ids']:users.setdefault(ident,[]).append(section)
    boundaries={}
    for ident,members in users.items():
        feature=features.get(int(ident))
        if len(members)<2 or feature is None:continue
        kind=feature.WhichOneof('feature_data')
        if kind not in ('road_line','road_edge'):continue
        line=np.array([(p.x,p.y) for p in getattr(feature,kind).polyline])
        if len(line)<2:continue
        routes=[SimpleNamespace(left=np.asarray(s['left']),right=np.asarray(s['right'])) for s in members]
        boundaries[ident]=_shared_nodes([line],routes)[0]
    for index,section in enumerate(sections):
        shared=[boundaries[i] for i in section['boundary_ids'] if i in boundaries]
        try:
            polygon=Polygon(np.r_[_canonical_side(np.asarray(section['left']),shared),
                                  _canonical_side(np.asarray(section['right']),shared)[::-1]])
        except ResetRejected as error:
            section['canonicalization_unavailable']=str(error);continue
        if polygon.is_valid and not polygon.is_empty:
            parts[index]=polygon
            section['canonical_polygon']=list(map(list,polygon.exterior.coords))
    if connected_endpoints:
        parts.extend(Polygon(join['polygon']) for join in mapped_connections(scenario,sections))
    return unary_union(parts), sections, omitted


def marking_snapshot(scenario):
    features = []
    for feature in scenario.map_features:
        if not feature.HasField('road_line'):
            continue
        kind = int(feature.road_line.type)
        # Native ASMC paint cost protects solid white/yellow centerlines.
        # WOMD provides no paint width. Do not invent one. Mixed passing-double
        # is explicitly retained as unsupported rather than renamed solid.
        pattern = 'solid' if kind in (2,3,6,7) else 'broken' if kind in (1,4,5) else 'unknown'
        features.append(dict(id=str(feature.id), feature_type='lane_marking',
            source_type=kind, attributes=dict(pattern=pattern,
                color='white' if kind in (1,2,3) else 'yellow' if kind in (4,5,6,7,8) else 'unknown',
                line_width_m=0., width_available=False, functional_role='lane_boundary_paint'),
            geometry=dict(coordinates=[[p.x,p.y] for p in feature.road_line.polyline])))
    return features


def rasterize(area):
    """RLE plus metadata. Full-cell coverage makes raster containment conservative."""
    if area.is_empty or not area.is_valid:
        raise ValueError('valid nonempty road required')
    xmin,ymin,xmax,ymax = area.bounds
    origin_x = np.floor(xmin/RESOLUTION)*RESOLUTION-RESOLUTION
    origin_y = np.floor(ymin/RESOLUTION)*RESOLUTION-RESOLUTION
    width = int(np.ceil((xmax-origin_x)/RESOLUTION))+1
    height = int(np.ceil((ymax-origin_y)/RESOLUTION))+1
    xs = origin_x+np.arange(width)*RESOLUTION
    lines = [f'{width} {height} {RESOLUTION:.17g} {origin_x:.17g} {origin_y:.17g}']
    shapely.prepare(area)
    cells = 0
    for row in range(height):
        y = origin_y+row*RESOLUTION
        boxes = shapely.box(xs, y, xs+RESOLUTION, y+RESOLUTION)
        covered = np.asarray(shapely.covers(area, boxes), dtype=bool)
        starts = np.flatnonzero(covered & ~np.r_[False, covered[:-1]])
        ends = np.flatnonzero(covered & ~np.r_[covered[1:],False])+1
        lines.extend(f'{row} {start} {end}' for start,end in zip(starts,ends))
        cells += int(covered.sum())
    if not cells:
        raise ValueError('no fully covered road raster cells')
    return ('\n'.join(lines)+'\n').encode(), dict(width=width,height=height,
        resolution=RESOLUTION,origin_x=float(origin_x),origin_y=float(origin_y),
        covered_cells=cells)


def write_road_snapshot(directory, scenario, ego_width, *, connected_endpoints=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    area, sections, omitted = mapped_road(scenario,ego_width,connected_endpoints=connected_endpoints)
    raster, grid = rasterize(area)
    grid['sha256'] = digest(raster)
    map_id = 'womd:'+scenario.scenario_id
    lines = dict(schema_version=SCHEMA, frame_id='map', map_id=map_id,
                 features=marking_snapshot(scenario))
    # Native footprint queries use the raster, including all holes. These
    # vector rings are descriptive; never fill holes in raster generation.
    parts = [area] if area.geom_type=='Polygon' else list(area.geoms)
    product = dict(schema_version=SCHEMA,frame_id='map',map_id=map_id,grid=grid,
        lines_sha256=digest(canonical(lines)),
        source_map_sha256=digest(b''.join(f.SerializeToString(deterministic=True) for f in scenario.map_features)),
        geometry_policy='COMMON_RAW_SHARED_BOUNDARIES_EXPLICIT_ENDPOINT_JOINS_FULL_CELL_COVERAGE',
        drivable_areas=[dict(validity='validated',polygon=list(map(list,p.exterior.coords)),
                            holes=[list(map(list,h.coords)) for h in p.interiors]) for p in parts],
        sections=sections,omitted=omitted,
        explicit_endpoint_connections=mapped_connections(scenario,sections) if connected_endpoints else [],
        unsupported_marking_ids=[f['id'] for f in lines['features'] if f['attributes']['pattern']=='unknown'])
    product['product_sha256'] = digest(canonical(product))
    (directory/'drivable.json').write_bytes(canonical(product))
    (directory/'lines.json').write_bytes(canonical(lines))
    header=f"# asmc.drivable_grid/v1 {product['product_sha256']} {grid['sha256']}\n".encode()
    (directory/'drivable_grid.rle').write_bytes(header+raster)
    verify_road_snapshot(directory)
    return product


def verify_road_snapshot(directory):
    directory=Path(directory)
    product=json.loads((directory/'drivable.json').read_bytes())
    stored=product['product_sha256']
    payload={k:v for k,v in product.items() if k!='product_sha256'}
    if product['schema_version']!=SCHEMA or digest(canonical(payload))!=stored:
        raise ValueError('road product identity mismatch')
    lines=(directory/'lines.json').read_bytes()
    if digest(lines)!=product['lines_sha256']:
        raise ValueError('road marking bytes mismatch')
    markings=json.loads(lines)
    if markings['map_id']!=product['map_id'] or markings['frame_id']!=product['frame_id']:
        raise ValueError('road marking frame mismatch')
    header,body=(directory/'drivable_grid.rle').read_bytes().split(b'\n',1)
    expected=f"# asmc.drivable_grid/v1 {stored} {product['grid']['sha256']}".encode()
    if header!=expected or digest(body)!=product['grid']['sha256']:
        raise ValueError('road raster bytes mismatch')
    return product
