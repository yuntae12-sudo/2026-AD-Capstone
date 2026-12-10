import ctypes as C
import json
from pathlib import Path

import pytest
import yaml

from autonav.integration.asmc.lane_map import lane_snapshot,write_lane_snapshot
from autonav.scenarios.vendor.waymo_open_dataset.protos import scenario_pb2

ROOT=Path(__file__).resolve().parents[3]/'outputs/asmc_pd_baseline_review'


def scenario():
    scene=scenario_pb2.Scenario(scenario_id='lane-control-fixture')
    for ident,y in [(1,0.),(2,3.)]:
        lane=scene.map_features.add(id=ident).lane
        lane.type=2;lane.speed_limit_mph=20.
        for x in [0.,10.,20.,30.]:lane.polyline.add(x=x,y=y,z=0.)
    neighbor=scene.map_features[0].lane.left_neighbors.add(feature_id=2,
        self_start_index=1,self_end_index=2,neighbor_start_index=1,neighbor_end_index=2)
    neighbor.boundaries.add(lane_start_index=1,lane_end_index=2,boundary_feature_id=3,boundary_type=1)
    return scene


def signal(lane):
    return dict(controlled_lane_id=str(lane),traffic_light_id='signal:'+str(lane),
                stop_point=[15.,3. if lane==2 else 0.],stop_point_source='CURRENT')


def test_input_preserves_segment_and_observed_control():
    links,nodes,audit=lane_snapshot(scenario(),[signal(2)])
    edge=links['links'][0]['womd_left_neighbors'][0]
    assert (edge['start_s'],edge['end_s'],edge['target'],edge['crossable'])==(10.,20.,'2',True)
    assert not links['links'][0]['can_move_left_lane']
    stop=next(n for n in nodes['nodes'] if n['on_stop_line'])
    assert stop['womd_controlled_link_id']=='2' and stop['womd_controlled_link_s']==15.
    assert audit['unsupported']==[]


def test_future_signal_geometry_is_rejected():
    with pytest.raises(ValueError,match='future'):
        lane_snapshot(scenario(),[signal(1)|{'stop_point_source':'FUTURE_LOG'}])


def test_unrelated_single_point_lane_is_preserved_as_unusable():
    scene=scenario();scene.map_features.add(id=99).lane.polyline.add(x=90,y=80,z=0)
    links,_,audit=lane_snapshot(scene,[])
    link=next(x for x in links['links'] if x['idx']=='99')
    assert len(link['points'])==1
    assert any(x['reason']=='DEGENERATE_LANE_GEOMETRY' for x in audit['unsupported'])


def test_empty_station_sequence_is_explicitly_unusable():
    from autonav.integration.asmc.lane_map import _stations
    assert _stations([]).size==0


@pytest.mark.parametrize('station,allowed',[(5.,False),(10.,True),(15.,True),(20.,False),(25.,False)])
def test_native_partial_adjacency_and_unrelated_signal(tmp_path,station,allowed):
    library=ROOT/'womd-native/liblane_probe.so'
    if not library.exists():pytest.skip('native WOMD lane build unavailable')
    write_lane_snapshot(tmp_path,scenario(),[signal(2)])
    lib=C.CDLL(str(library));lib.lane_probe.argtypes=[C.c_char_p];lib.lane_probe.restype=C.c_char_p
    request=dict(links=str(tmp_path/'links.json'),nodes=str(tmp_path/'nodes.json'),route=['1'],lane='1',station=station)
    result=yaml.safe_load(lib.lane_probe(json.dumps(request).encode()))
    assert 'error' not in result
    assert result['left_allowed']==allowed
    assert not result['has_stop']
    request.update(route=['2'],lane='2')
    result=yaml.safe_load(lib.lane_probe(json.dumps(request).encode()))
    assert result['has_stop'] and result['stop_lane']=='2'
    assert result['stop_s']==pytest.approx(15.)
