import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import check_trajectory
from autonav.scenarios.road_geometry import Route
from autonav.planning.interpolation import interpolation_scope
from autonav.planning.references.sac_linear_model import linear_candidate_scope
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times


@pytest.mark.parametrize('low_speed', [False, True])
def test_observed_stop_near_road_edge_keeps_footprint_and_pd_on_road(low_speed):
    """Replay tick5 geometry that previously triggered 190 emergency ticks.

    The saved old XY fails the actual checker; solve a new path from the same
    anchor/map/longitudinal profile and verify it with that unchanged checker.
    No WOMD load, learned weights, or future traffic states are used.
    """
    d = json.loads((Path(__file__).parents[1] / 'fixtures/stop_corridor_13aa.json').read_text())
    if low_speed:
        d.update(json.loads((Path(__file__).parents[1] /
                             'fixtures/stop_corridor_low_speed_13aa.json').read_text()))
    ego = Ego(**{k: np.array(v) if isinstance(v, list) else v for k, v in d['ego'].items()})
    route = Route(**{k: np.array(v) if k in ('center','left','right','polygon','speeds') else
                     tuple(v) if isinstance(v,list) else v for k,v in d['route'].items()})
    e = SimpleNamespace(ego=ego, route=route, memory=PDMemory(**d['memory']), longitudinal_kp=10.)

    def trajectory(points):
        return Trajectory(SimpleNamespace(generated_tick=0, anchor_world_xy=ego.position,
            anchor_yaw=ego.yaw, anchor_velocity_world=ego.velocity,
            anchor_acceleration_world=ego.acceleration, xy_world=np.asarray(points)))

    with interpolation_scope(d['interpolation_method']):
        old = check_trajectory(trajectory(d['baseline_xy']), ego, route, [], e.memory, 0,
                               longitudinal_kp=10.)
        assert old.reason == 'PREDICTED_OFFROAD'
        distances = np.asarray(d['distances'])
        with linear_candidate_scope():
            points = pd_corridor_lateral_profile(e, distances,
                extra_times=low_speed_constraint_times(ego, distances),
                coordinate_jerk_limit=None, physical_limits=True, map_bounded_knots=True,
                road_moving_threshold=.01)
        assert points is not None
        new = check_trajectory(trajectory(points), ego, route, [], e.memory, 0,
                               longitudinal_kp=10.)
        assert new.valid, new
