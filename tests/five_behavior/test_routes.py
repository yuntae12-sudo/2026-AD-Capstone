"""Map interpretation regressions; fixtures are not real WOMD coverage evidence."""
import numpy as np
import pytest

from autonav.environment.five_behavior.routes import mapped_route, mapped_sections, merge_join
from autonav.environment.womd_control.geometry import ResetRejected, build_route
from autonav.scenarios.five_behavior_selection import LoggedCandidateProbe, describe_candidates, logged_ego
from tests.five_behavior.scenes import scene


def test_short_mapped_approach_preserves_stop_and_explicit_destination():
    p=scene(merge=False)
    lane=next(f.lane for f in p.map_features if f.id==1)
    del lane.polyline[17:]  # original -20..60m, no invented continuation
    for b in list(lane.left_boundaries)+list(lane.right_boundaries):b.lane_end_index=16
    successor=p.map_features.add(id=91).lane
    successor.interpolating=True;successor.entry_lanes.append(1)
    successor.polyline.add(x=60,y=0);successor.polyline.add(x=100,y=0)
    lane.exit_lanes.append(91)
    for _ in range(200):
        light=p.dynamic_map_states.add().lane_states.add(lane=91,state=4)
        light.stop_point.x=58
    ego=logged_ego(p.tracks[0],2)
    with pytest.raises(ResetRejected):build_route(p,ego,2,extended=True)
    route=mapped_route(p,ego,2)
    assert route.lane_ids==(1,)
    assert route.center[-1,0]==60
    e=LoggedCandidateProbe().prepare(p,2)
    stop=describe_candidates(e)['STOP']
    assert stop['evidence']['classification']=='SIGNAL_RED'
    assert stop['evidence']['lane_id']==91
    assert stop['evidence']['target_distance_m']<route.goal_s-route.start_s
    # A physically disconnected connector cannot lend the approach its controls.
    successor.polyline[0].x=85
    assert not LoggedCandidateProbe().prepare(p,2)._signals()


def test_missing_boundary_is_split_and_not_filled():
    p=scene(merge=False);features={int(f.id):f for f in p.map_features};lane=features[1].lane
    lane.left_boundaries[0].lane_end_index=10
    lane.left_boundaries.add(lane_start_index=15,lane_end_index=len(lane.polyline)-1,
                            boundary_feature_id=30,boundary_type=1)
    sections=mapped_sections(lane,features,2)
    assert [(x[4],x[5]) for x in sections]==[(0,11),(15,len(lane.polyline))]
    ego=logged_ego(p.tracks[0],2)
    with pytest.raises(ResetRejected,match='MAPPED_PREFIX_TOO_SHORT'):
        mapped_route(p,ego,2)


def test_merge_follows_multiple_segments_but_not_parallel_or_disconnected_lanes():
    p=scene(merge=False);p.ClearField('map_features')
    def add(lid,points,entry=(),exit=()):
        lane=p.map_features.add(id=lid).lane
        lane.entry_lanes.extend(entry);lane.exit_lanes.extend(exit)
        for x,y in points:lane.polyline.add(x=x,y=y)
        return lane
    add(1,[(0,0),(40,0)],exit=[11]);add(2,[(0,4),(40,4)],exit=[12])
    add(11,[(40,0),(70,0)],entry=[1],exit=[9])
    branch=add(12,[(40,4),(70,0)],entry=[2],exit=[9])
    add(9,[(70,0),(140,0)],entry=[11,12])
    lanes={int(f.id):f.lane for f in p.map_features}
    join=merge_join(lanes,1,2,np.array([10.,0.]),80)
    assert join['lane_id']==9
    assert join['source_distance_m']==pytest.approx(60)
    assert merge_join(lanes,1,2,np.array([10.,0.]),50) is None
    branch.polyline[-1].y=4
    assert merge_join(lanes,1,2,np.array([10.,0.]),80) is None
    branch.polyline[-1].y=0;branch.ClearField('exit_lanes')
    assert merge_join(lanes,1,2,np.array([10.,0.]),80) is None


def test_legacy_full_route_keeps_its_geometry_and_destination():
    p=scene(merge=False);ego=logged_ego(p.tracks[0],2)
    before=build_route(p,ego,2,extended=True);after=mapped_route(p,ego,2)
    assert before.route_id==after.route_id and before.goal_s==after.goal_s
    np.testing.assert_array_equal(before.polygon,after.polygon)


def test_neighbor_validates_inherited_goal_before_temporary_endpoint(monkeypatch):
    from autonav.environment.womd_control.geometry import Route
    p=scene(merge=False);lane=next(f.lane for f in p.map_features if f.id==1)
    del lane.polyline[17:]
    for b in list(lane.left_boundaries)+list(lane.right_boundaries):b.lane_end_index=16
    ego=logged_ego(p.tracks[0],2)
    contains=Route.contains
    # Model an unusable endpoint footprint without changing the usable corridor.
    monkeypatch.setattr(Route,'contains',lambda self,xy,*args,**kw:
                        xy[0]<=55 and contains(self,xy,*args,**kw))
    with pytest.raises(ResetRejected,match='GOAL_OUTSIDE'):
        mapped_route(p,ego,2,start_lane_id=1)
    route=mapped_route(p,ego,2,start_lane_id=1,goal_world=np.array([50.,0.]))
    from autonav.environment.womd_control.geometry import sample
    np.testing.assert_allclose(sample(route.center,route.goal_s),[50.,0.])
    with pytest.raises(ResetRejected,match='GOAL_OUTSIDE'):
        mapped_route(p,ego,2,start_lane_id=1,goal_world=np.array([59.,0.]))


def test_common_stop_sign_applies_to_approach_before_a_turn_is_selected():
    p=scene(merge=False);lane=next(f.lane for f in p.map_features if f.id==1)
    del lane.polyline[17:]
    for b in list(lane.left_boundaries)+list(lane.right_boundaries):b.lane_end_index=16
    for lid in (91,92):
        successor=p.map_features.add(id=lid).lane;successor.entry_lanes.append(1)
        successor.polyline.add(x=60,y=0);successor.polyline.add(x=90,y=lid-91)
        lane.exit_lanes.append(lid)
    sign=p.map_features.add(id=99).stop_sign;sign.lane.extend([91,92]);sign.position.x=58;sign.position.y=3
    e=LoggedCandidateProbe().prepare(p,2)
    assert describe_candidates(e)['STOP']['evidence']['classification']=='STOP_SIGN'
    sign.lane.remove(92)
    assert not LoggedCandidateProbe().prepare(p,2)._map_stops()
    for _ in range(200):
        states=p.dynamic_map_states.add().lane_states
        states.add(lane=91,state=4).stop_point.x=58
        states.add(lane=92,state=6).stop_point.x=58
    assert not LoggedCandidateProbe().prepare(p,2)._signals()
