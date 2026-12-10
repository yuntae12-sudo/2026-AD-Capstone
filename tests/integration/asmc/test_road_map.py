import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from autonav.integration.asmc.road_map import canonical, digest, rasterize, verify_road_snapshot, SCHEMA
from autonav.integration.asmc.road_map import mapped_connections


@pytest.mark.parametrize('area',[
    box(-2,-2,3,3),
    Polygon([(0,0),(4,0),(4,4),(0,4)],holes=[[(1,1),(2,1),(2,2),(1,2)]]),
    shapely.union_all([box(0,0,2,3),box(2.3,0,4,3)]),
    Polygon([(0,0),(4,1),(2,3)]),
])
def test_raster_admits_only_full_covered_cells(area):
    data,g=rasterize(area)
    cells=[]
    for line in data.decode().splitlines()[1:]:
        row,start,end=map(int,line.split())
        for col in range(start,end):
            x=g['origin_x']+col*.2;y=g['origin_y']+row*.2
            cells.append(box(x,y,x+.2,y+.2))
    assert len(cells)==g['covered_cells']
    assert np.all(shapely.covers(area,cells))
    # Native sampling is separately checked; this assertion covers data only.
    assert not shapely.union_all(cells).difference(area).area > 1e-12


def snapshot(directory):
    body,grid=rasterize(box(0,0,5,5));grid['sha256']=digest(body)
    lines=dict(schema_version=SCHEMA,map_id='womd:fixture',frame_id='map',features=[])
    product=dict(schema_version=SCHEMA,map_id='womd:fixture',frame_id='map',grid=grid,
                 lines_sha256=digest(canonical(lines)))
    product['product_sha256']=digest(canonical(product))
    (directory/'drivable.json').write_bytes(canonical(product))
    (directory/'lines.json').write_bytes(canonical(lines))
    header=f"# asmc.drivable_grid/v1 {product['product_sha256']} {grid['sha256']}\n".encode()
    (directory/'drivable_grid.rle').write_bytes(header+body)


@pytest.mark.parametrize('file',['drivable.json','lines.json','drivable_grid.rle'])
def test_changed_bytes_cannot_keep_the_old_identity(tmp_path,file):
    snapshot(tmp_path)
    verify_road_snapshot(tmp_path)
    path=tmp_path/file
    if file=='drivable.json':
        value=json.loads(path.read_bytes());value['grid']['origin_x']+=.2
        path.write_bytes(canonical(value))
    else:path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='mismatch'):
        verify_road_snapshot(tmp_path)


def test_only_explicit_complete_endpoint_connections_add_measured_quad():
    from types import SimpleNamespace as S
    def feature(ident,entry,exit):
        return S(id=ident,lane=S(entry_lanes=entry,exit_lanes=exit,polyline=[0,1]),HasField=lambda key:key=='lane')
    scenario=S(map_features=[feature(1,[],[2]),feature(2,[1],[])])
    def section(ident,x):
        return dict(lane_id=str(ident),first_index=0,end_index_exclusive=2,
                    center=[[x,0],[x+1,0]],left=[[x,2],[x+1,2]],right=[[x,-2],[x+1,-2]])
    sections=[section(1,0),section(2,1.5)]
    joins=mapped_connections(scenario,sections)
    assert len(joins)==1 and Polygon(joins[0]['polygon']).area==2.
    scenario.map_features[0].lane.exit_lanes=[2,3]
    assert not mapped_connections(scenario,sections) # no fork selection
    scenario.map_features[0].lane.exit_lanes=[2]
    sections[0]['end_index_exclusive']=1
    assert not mapped_connections(scenario,sections) # interior missing coverage
    sections[0]['end_index_exclusive']=2;sections[1]=section(2,2.1)
    assert not mapped_connections(scenario,sections) # existing common 1m limit


def test_native_map_restores_identified_shared_curve_without_filling_median(monkeypatch):
    from types import SimpleNamespace as S
    import autonav.integration.asmc.road_map as module
    raw=np.array([[0.,0.],[2.,.2],[5.,-.15],[8.,.1],[10.,0.]])
    parts={}
    features=[]
    for ident,indices,upper in [(1,[0,1,3,4],True),(2,[0,2,4],False)]:
        shared=raw[indices];outer=np.c_[shared[:,0],np.full(len(shared),3. if upper else -3.)]
        center=(shared+outer)/2
        left,right=(outer,shared) if upper else (shared,outer)
        lane=S(polyline=list(range(len(center))),entry_lanes=[],exit_lanes=[],ident=ident)
        features.append(S(id=ident,lane=lane,HasField=lambda kind:kind=='lane'))
        parts[ident]=[(center,left,right,(50,),0,len(center))]
    features.append(S(id=50,HasField=lambda kind:False,WhichOneof=lambda kind:'road_line',
                      road_line=S(polyline=[S(x=x,y=y) for x,y in raw])))
    monkeypatch.setattr(module,'mapped_sections',lambda lane,*args,**kwargs:parts[lane.ident])
    area,sections,_=module.mapped_road(S(map_features=features),1.,connected_endpoints=True)
    assert area.area==pytest.approx(60.) and not area.interiors
    assert all('canonical_polygon' in section for section in sections)
    # A distinct median whose edges do not lie on that raw feature stays absent.
    for ident,rows in parts.items():
        center,left,right,ids,start,end=rows[0]
        if ident==1:right[:,1]=1.
        else:left[:,1]=-1.
    area,_,_=module.mapped_road(S(map_features=features),1.,connected_endpoints=True)
    assert area.area==pytest.approx(40.)
