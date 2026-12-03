"""A real restart anchor where the former curve jerk heuristic rejected all paths."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import check_trajectory
from autonav.scenarios.road_geometry import Route
from autonav.planning.interpolation import interpolation_scope
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_next_anchor import next_anchor_scope
from autonav.planning.references.sac_stationary_suffix import stationary_suffix_scope
from autonav.planning.references.sac_linear_model import linear_candidate_scope
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times


def test_physical_lateral_constraints_replace_obsolete_launch_jerk_heuristic():
    d=json.loads((Path(__file__).parents[1]/'fixtures/finite_map_launch_stop58740.json').read_text())
    ego=Ego(**{k:np.array(v) if isinstance(v,list) else v for k,v in d['ego'].items()})
    route=Route(**{k:np.array(v) if k in ('center','left','right','polygon','speeds') else tuple(v) if isinstance(v,list) else v for k,v in d['route'].items()})
    memory=PDMemory(**d['memory']);ref=d['reference'];env=SimpleNamespace(ego=ego,route=route,memory=memory,longitudinal_kp=10.)
    forward=ego.velocity/ego.speed
    params=dict(speed=ego.speed,acceleration=float(ego.acceleration@forward),
        desired=ref['desired_speed_mps'],first_reference=ref['requested_first_reference_speed_mps'],
        distance=ref['known_distance_m'],memory=memory,longitudinal_kp=10.)
    roundoff=float(np.linalg.norm(np.spacing(np.abs(ego.position).astype(np.float32)).astype(float)))
    with interpolation_scope('local_five_point_v1'),stationary_suffix_scope(),next_anchor_scope(include_implicit_ceiling=True,position_reserve_m=roundoff):
        assert pd_bounded_profile(**params,budget=4.) is None
        distances=pd_bounded_profile(**params,budget=16.)
        assert distances is not None
        suffix=None;seen=set()
        for _ in range(5):
            with linear_candidate_scope(suffix):
                xy=pd_corridor_lateral_profile(env,distances,
                    extra_times=low_speed_constraint_times(ego,distances),coordinate_jerk_limit=None,
                    physical_limits=True,map_bounded_knots=True,road_moving_threshold=.01)
            assert xy is not None
            tr=Trajectory(SimpleNamespace(generated_tick=180,anchor_world_xy=ego.position,
                anchor_yaw=ego.yaw,anchor_velocity_world=ego.velocity,
                anchor_acceleration_world=ego.acceleration,xy_world=xy))
            actual=(tr.edited_indices[0],False) if tr.edited_indices else None
            if actual==suffix:break
            assert actual not in seen
            seen.add(actual);suffix=actual
        checked=check_trajectory(tr,ego,route,[],memory,180,longitudinal_kp=10.)
        assert checked.valid,checked
