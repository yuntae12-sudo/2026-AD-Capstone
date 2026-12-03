import numpy as np
from autonav.environment.five_behavior.boundary_projection import connected_boundary_projection


def test_shared_marking_endpoint_uses_connected_polyline_not_clamped_endpoint():
    a=np.array([[0.,2.],[5.,2.]])
    b=np.array([[5.,2.],[10.,2.]])
    for first in (a,a[::-1]):
        for second in (b,b[::-1]):
            got=connected_boundary_projection(np.array([5.4,0.]),5,[(0,5,first),(5,10,second)])
            np.testing.assert_allclose(got,[5.4,2.])


def test_missing_segment_or_multiple_index_conflict_is_not_filled():
    a=np.array([[0.,2.],[5.,2.]])
    b=np.array([[5.000001,2.],[10.,2.]])
    assert connected_boundary_projection(np.array([5.4,0.]),5,[(0,5,a),(5,10,b)]) is None
    b[0]=a[-1]
    assert connected_boundary_projection(np.array([5.4,0.]),5,[(0,6,a),(5,10,b)]) is None
    assert connected_boundary_projection(np.array([5.4,0.]),5,[(0,5,a),(5,10,b),(5,10,b)]) is None


def test_route_recovers_observed_seam_without_moving_existing_goal():
    from types import SimpleNamespace as NS
    from tests.five_behavior.scenes import scene
    from autonav.environment.five_behavior.routes import mapped_sections
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_selection import logged_ego
    from autonav.environment.womd_control.geometry import sample
    p=scene(merge=False);features={int(f.id):f for f in p.map_features};lane=features[1].lane
    seam=20;join=lane.polyline[seam].x-.4
    line=features[30].road_line;line.ClearField('polyline')
    line.polyline.add(x=-20,y=2);line.polyline.add(x=join,y=2)
    extra=p.map_features.add(id=300);extra.road_line.type=2
    extra.road_line.polyline.add(x=join,y=2);extra.road_line.polyline.add(x=250,y=2)
    features[300]=extra
    lane.left_boundaries[0].lane_end_index=seam
    lane.left_boundaries.add(lane_start_index=seam,lane_end_index=len(lane.polyline)-1,
                            boundary_feature_id=300,boundary_type=2)
    assert len(mapped_sections(lane,features,2.))==2
    repaired=mapped_sections(lane,features,2.,connected_endpoints=True)
    assert len(repaired)==1
    np.testing.assert_allclose(repaired[0][1][seam],[lane.polyline[seam].x,2.])
    ego=logged_ego(p.tracks[0],2)
    old=FiveBehaviorEnvironment._build_route(NS(settings={}),p,ego,2)
    new=FiveBehaviorEnvironment._build_route(NS(settings={'mapped_boundary_projection':'connected_endpoint_v2'}),p,ego,2)
    assert new.length>old.length
    np.testing.assert_allclose(sample(old.center,old.goal_s),sample(new.center,new.goal_s))
    # Additional ambiguous or missing declarations must not be hidden by the
    # ordering of the two connected entries.
    duplicate=lane.left_boundaries.add()
    duplicate.CopyFrom(lane.left_boundaries[-2])
    assert len(mapped_sections(lane,features,2.,connected_endpoints=True))==2
    duplicate.boundary_feature_id=999999
    assert len(mapped_sections(lane,features,2.,connected_endpoints=True))==1
    assert mapped_sections(lane,features,2.,connected_endpoints=True)[0][-1]==seam
    del lane.left_boundaries[-1]
    # A genuinely missing endpoint remains split, even with the option enabled.
    extra.road_line.polyline[0].x+=.01
    assert len(mapped_sections(lane,features,2.,connected_endpoints=True))==2
