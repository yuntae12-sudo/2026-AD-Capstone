import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.control import Ego
from autonav.safety.types import CheckResult
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import _reference_kinematics
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times
from autonav.planning.references.sac_lateral_profile import bounded_lateral_profile


@pytest.mark.parametrize('case',json.loads((Path(__file__).parents[1]/'fixtures/avoid_replan_curvature_rate.json').read_text())['cases'])
def test_recorded_lateral_replan_failure_is_removed_without_changing_actual_anchor(case):
    values=case['ego'].copy()
    for key in ('position','velocity','acceleration'):values[key]=np.array(values[key])
    ego=Ego(**values);e=NS(ego=ego,route=NS(center=np.array(case['route_center'])))
    def check(points):
        tr=Trajectory(NS(generated_tick=case['tick'],anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
            anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,xy_world=points))
        np.testing.assert_allclose(tr.evaluate(tr.start,1),ego.velocity,atol=1e-12)
        np.testing.assert_allclose(tr.evaluate(tr.start,2),ego.acceleration,atol=1e-12)
        return _reference_kinematics(tr,case['tick'],case['max_other_speed'])
    original=check(np.array(case['original_candidate']))
    assert isinstance(original,CheckResult) and 'curvature_rate' in original.violations
    distances=np.array(case['distances'])
    points=bounded_lateral_profile(e,distances,extra_times=low_speed_constraint_times(ego,distances))
    assert points is not None
    assert not isinstance(check(points),CheckResult)


def test_mapped_sections_do_not_fill_a_gap_or_extend_a_missing_road():
    from shapely.geometry import Polygon
    from autonav.planning.references.sac_lateral_corridor import lateral_section
    a=Polygon([[-10,-2],[10,-2],[10,2],[-10,2]])
    b=Polygon([[-10,4],[10,4],[10,7],[-10,7]])
    normal=np.array([0.,1.])
    assert lateral_section(a.union(b),np.zeros(2),normal)==(-2.,2.)
    assert lateral_section(a.union(b),np.array([0.,5.]),normal)==(-1.,2.)
    assert lateral_section(a,np.array([11.,0.]),normal) is None


def test_target_lane_progress_cap_uses_current_predicted_crossing_and_keeps_other_lane_clear():
    from dataclasses import replace
    from autonav.planning.references.sac_pd_reference_v36 import target_lane_progress_limit
    ego=Ego(np.zeros(2),np.array([3.,0.]),np.zeros(2),True,0.,4.,2.)
    other=replace(ego,position=np.array([15.,4.]),velocity=np.zeros(2))
    objects=[other]
    e=NS(ego=ego,target_route=NS(center=np.array([[-10.,0.],[100.,0.]])),_check_objects=lambda:objects)
    assert target_lane_progress_limit(e,30.)==30.
    objects[:]=[replace(other,velocity=np.array([0.,-1.]))]
    assert target_lane_progress_limit(e,30.)==pytest.approx(10.65)
    objects[:]=[replace(other,position=np.array([-15.,0.]))]
    assert target_lane_progress_limit(e,30.)==30.
