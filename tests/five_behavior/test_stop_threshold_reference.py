import json
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.contracts.control import Ego
from autonav.safety.types import CheckResult
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import _reference_kinematics
from autonav.planning.references.sac_lateral_profile import bounded_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times
from autonav.planning.references.sac_pd_reference_v26 import ApproachingRearStopReference


@pytest.mark.parametrize('case',json.loads((Path(__file__).parents[1]/'fixtures/stop_threshold_curvature_rate.json').read_text())['cases'])
def test_near_rest_constraint_roots_pass_unchanged_production_kinematics(case):
    ego=Ego(np.array(case['position']),np.array(case['velocity']),np.array(case['acceleration']),True,case['yaw'],5.286,2.332)
    e=NS(ego=ego,route=NS(center=np.array(case['route_center'])))
    distances=np.array(case['distances'])
    def check(points):
        tr=Trajectory(NS(generated_tick=0,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
            anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,xy_world=points))
        np.testing.assert_allclose(tr.evaluate(0.,1),ego.velocity,atol=1e-12)
        np.testing.assert_allclose(tr.evaluate(0.,2),ego.acceleration,atol=1e-12)
        return _reference_kinematics(tr,0,case['max_other_speed'])
    before=check(np.array(case['original_candidate']))
    assert isinstance(before,CheckResult) and 'curvature_rate' in before.violations
    points=bounded_lateral_profile(e,distances,extra_times=low_speed_constraint_times(ego,distances))
    assert points is not None
    assert not isinstance(check(points),CheckResult)


def test_rear_clearance_does_not_toggle_with_observed_deceleration_and_excludes_map_stops():
    ego=Ego(np.zeros(2),np.array([1.,0.]),np.zeros(2),True,0.,5.,2.)
    rear=replace(ego,position=np.array([-8.,0.]),velocity=np.array([2.,0.]))
    e=NS(ego=ego,command=NS(draft=NS(maneuver=Maneuver.STOP)),stop_reasons={'traffic'},
         _map_stops=lambda:[],_check_objects=lambda:[rear])
    reference=ApproachingRearStopReference(None)
    assert reference.rear_braking_traffic_stop(e)
    rear=replace(rear,prediction_deceleration_mps2=1.)
    assert reference.rear_braking_traffic_stop(e)
    rear=replace(rear,position=np.array([-8.,4.]))
    assert not reference.rear_braking_traffic_stop(e)
    rear=replace(rear,position=np.array([-8.,0.]))
    e._map_stops=lambda:[(10.,'sign',1)]
    assert not reference.rear_braking_traffic_stop(e)
    e._map_stops=lambda:[];e.stop_reasons={'traffic','sign:1'}
    assert not reference.rear_braking_traffic_stop(e)
