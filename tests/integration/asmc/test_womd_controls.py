from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from autonav.integration.asmc.road_controls import RoadControlObserver


def environment():
    e=SimpleNamespace(tick=0,ego=SimpleNamespace(position=np.array([7.5,0.]),speed=0.,length=4.),
        route=SimpleNamespace(center=np.array([[0.,0.],[30.,0.]])),stop_sign_served=set(),
        settings=dict(stop_line_margin_m=.5,stop_position_tolerance_m=1.,
                      stop_speed_tolerance_mps=.2,completion_dwell_ticks=10))
    e._map_stops=lambda:[(0.,np.array([10.,0.]),'sign:1'),(10.,np.array([20.,0.]),'signal:2')]
    return e


def test_sign_requires_dwell_and_never_releases_blocked_light():
    e=environment();observer=RoadControlObserver()
    for tick in range(10):
        e.tick=tick
        first=observer.observe(e,planner_stop_buffer=.5)
        assert observer.observe(e,planner_stop_buffer=.5)==first
        assert len(first['controls'])==2 and not e.stop_sign_served
    e.tick=10;result=observer.observe(e,planner_stop_buffer=.5)
    assert result['served_sign_ids']==[1]
    assert [c['reason'] for c in result['controls']]==['signal:2']
    assert result['controls'][0]['target_s']==17.5
    assert result['controls'][0]['command_xy']==[18.,0.]


def test_motion_or_wrong_position_resets_sign_dwell():
    e=environment();observer=RoadControlObserver()
    for tick in range(8):
        e.tick=tick;observer.observe(e,planner_stop_buffer=.5)
    e.tick=8;e.ego.speed=.3
    assert observer.observe(e,planner_stop_buffer=.5)['dwell_ticks']['sign:1']==0
    e.tick=9;e.ego.speed=0.;e.ego.position[0]=9.
    assert observer.observe(e,planner_stop_buffer=.5)['dwell_ticks']['sign:1']==0
    e.tick=0
    with pytest.raises(ValueError,match='reset per episode'):observer.observe(e,planner_stop_buffer=.5)


def test_original_native_motion_evidence_on_world_observations(tmp_path):
    root=Path(__file__).resolve().parents[3]
    native=root/'src/autonav/integration/asmc/native'
    geometry=root/'outputs/asmc_pd_baseline_review/upstream/src/asmc_geometry/include'
    if not geometry.exists():pytest.skip('pinned ASMC source unavailable')
    source=tmp_path/'motion.cpp'
    source.write_text(r'''
#include "womd_behavior.hpp"
#include <array>
#include <cassert>
struct Point {double x=0,y=0,z=0;};
struct Object {int id=1;Point center;std::array<Point,8> obb_corners;double vx=5;};
void move(Object& o,double x) {
 o.center.x=x;
 for(int i=0;i<8;++i)o.obb_corners[i]={x+(i%2?2.:-2.),i%4<2?1.:-1.,0.};
}
int main(){
 autonav_asmc::ObservedMotion moving,rest;Object o;
 move(o,0);assert(moving.classify(o,1.)==0);
 assert(moving.classify(o,1.)==0); // same packet isn't new evidence
 move(o,.5);assert(moving.classify(o,1.1)==0);
 move(o,1.);assert(moving.classify(o,1.2)==3);assert(o.vx==5);
 move(o,1.5);assert(moving.classify(o,2.)==0); // stale gap resets
 move(o,0.);
 for(int i=0;i<10;++i)assert(rest.classify(o,1.+i*.1)==0);
 assert(rest.classify(o,2.1)==1);
 move(o,.5);assert(rest.classify(o,2.2)==0); // abrupt start needs confirmation
 move(o,1.);assert(rest.classify(o,2.3)==3);
}
''')
    binary=tmp_path/'motion'
    subprocess.run(['g++','-std=c++17','-I'+str(native),'-I'+str(geometry),str(source),'-o',str(binary)],check=True,capture_output=True)
    subprocess.run([str(binary)],check=True,capture_output=True)


def test_road_stop_uses_native_route_station_for_priority(tmp_path):
    root=Path(__file__).resolve().parents[3]
    native=root/'src/autonav/integration/asmc/native'
    geometry=root/'outputs/asmc_pd_baseline_review/upstream/src/asmc_geometry/include'
    if not geometry.exists():pytest.skip('pinned ASMC source unavailable')
    source=tmp_path/'stop.cpp'
    source.write_text(r'''
#include "womd_behavior.hpp"
#include <cassert>
struct Route {
 bool valid=true;
 bool projectEgo(double x,double y,double* s,double* d,std::string* link) const {
  *s=x+36.65;*d=y;*link="native";return valid;
 }
};
int main() {
 autonav_asmc::RoadStop stop;stop.active=true;stop.x=7.;stop.y=0.;stop.target_s=3.;
 auto mapped=stop.on_route(Route{});
 assert(std::abs(mapped.target_s-43.65)<1e-10);
 assert(stop.target_s==3. && mapped.x==7.); // original coordinate/pose preserved
 bool rejected=false;
 try {stop.on_route(Route{false});}catch(const std::invalid_argument&) {rejected=true;}
 assert(rejected);
 stop.active=false;assert(!stop.on_route(Route{false}).active);
}
''')
    binary=tmp_path/'stop'
    subprocess.run(['g++','-std=c++17','-I'+str(native),'-I'+str(geometry),str(source),'-o',str(binary)],check=True,capture_output=True)
    subprocess.run([str(binary)],check=True,capture_output=True)
def test_shared_convergence_connector_does_not_expand_measured_road():
    import numpy as np
    from shapely.geometry import Polygon,Point
    from shapely.ops import unary_union
    from autonav.integration.asmc.merge_missions import prepare_merge_inputs
    def lane(center,previous,following):
        return dict(centerline=center,predecessors=previous,successors=following,
                    left_neighbors=[],right_neighbors=[],type=1)
    graph=dict(scene_id='join-fixture',static_map_sha256='a'*64,lanes={
        '1':lane([[0,1],[5,1],[10,1]],[],['3']),
        '2':lane([[0,2],[5,2],[10,2]],[],['3']),
        '3':lane([[12,1],[16,1],[20,1]],['1','2'],[])})
    def section(ident,left,right):
        return dict(lane_id=ident,first_index=0,end_index_exclusive=3,left=left,right=right)
    sections=[section('1',[[0,2],[5,2],[10,2]],[[0,0],[5,0],[10,0]]),
              section('2',[[0,3],[5,3],[10,3]],[[0,1],[5,1],[10,1]]),
              section('3',[[12,2],[16,2],[20,2]],[[12,0],[16,0],[20,0]])]
    connector=dict(source_lane_id='1',target_lane_id='3',polygon=[[10,0],[12,0],[12,2],[10,2]])
    road=dict(sections=sections,explicit_endpoint_connections=[connector])
    args=(graph,road,np.array([[0,1],[20,1]]),['1','3'])
    product,_,audit=prepare_merge_inputs(*args,length=2,width=1,completion_progress=2)
    lanes={l['id']:l for l in product['lanes']}
    assert Polygon(lanes['lane:2']['polygon']).covers(Point(11,1.5))
    assert audit['shared_convergence_joins']==[dict(lane_id='2',connector_source='1',successor='3')]
    original=unary_union([Polygon(s['left']+s['right'][::-1]) for s in sections]+[Polygon(connector['polygon'])])
    actual=unary_union([Polygon(a['polygon']) for a in product['drivable_areas']])
    assert original.symmetric_difference(actual).area==0
    # A crossing approach sharing a downstream ID cannot acquire this region.
    graph['lanes']['2']['centerline']=[[5,-4],[5,0],[5,4]]
    crossed,_,audit=prepare_merge_inputs(*args,length=2,width=1,completion_progress=2)
    other=next(l for l in crossed['lanes'] if l['id']=='lane:2')
    assert not Polygon(other['polygon']).covers(Point(11,1.5))
    assert audit['shared_convergence_joins']==[]
