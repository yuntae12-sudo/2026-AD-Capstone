"""A new FOLLOW target must satisfy the checker's initial physical order."""
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.contracts.control import Ego
from autonav.safety.trajectory import _following_order
from autonav.scenarios.road_geometry import Route


def scene():
    center=np.array([[0.,0.],[100.,0.]])
    route=Route('r',(1,),center,center+[0,4],center-[0,4],
        np.array([[0,4],[100,4],[100,-4],[0,-4]]),np.array([15.,15.]),0.,90.,())
    ego=Ego(np.array([10.,0.]),np.array([10.,0.]),np.zeros(2),True,0.,5.,2.)
    objects={1:replace(ego,position=np.array([11.3,3.2]),velocity=np.zeros(2)),
             2:replace(ego,position=np.array([40.,0.]),velocity=np.zeros(2))}
    e=NS(ego=ego,route=route,_objects=lambda:objects,
         _scenario=NS(tracks=[NS(id=k,object_type=1) for k in objects]),
         settings={'follow_target_order':'physical_front_rear_v2',
                   'experimental_lead_binding':{'model':'lane_occupancy_v1','status':'COMPARISON_ONLY_NOT_ADOPTED'}})
    return e,objects


def test_ordered_binding_does_not_issue_immediately_invalid_follow_to_side_car():
    e,objects=scene()
    assert not _following_order([e.ego],e.route,objects[1],[0.])[0]
    assert _following_order([e.ego],e.route,objects[2],[0.])[0]
    assert FiveBehaviorEnvironment._lead(e)==2
    # Rejecting it as a command target must not erase it from collision checks.
    assert set(e._objects())=={1,2}


def test_ordered_binding_keeps_close_front_target_without_enforcing_desired_gap():
    e,objects=scene()
    objects[1]=replace(objects[1],position=np.array([15.1,0.]))
    assert _following_order([e.ego],e.route,objects[1],[0.])[0]
    # 0.1m physical longitudinal gap is not the reward's 3m+1.5s headway.
    assert FiveBehaviorEnvironment._lead(e)==1


def test_legacy_binding_remains_reproducible():
    e,_=scene();e.settings.pop('follow_target_order')
    assert FiveBehaviorEnvironment._lead(e)==1


def test_ordered_binding_returns_none_if_only_alongside_object_exists():
    e,objects=scene();objects.pop(2)
    assert FiveBehaviorEnvironment._lead(e) is None
