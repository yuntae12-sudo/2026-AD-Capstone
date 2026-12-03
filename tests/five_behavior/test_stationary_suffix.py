"""Regression for actual near-rest model/execution regime mismatches."""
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
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times
from autonav.planning.references.sac_linear_model import linear_candidate_scope
from autonav.planning.references.sac_stationary_suffix import stationary_suffix_scope, stationary_suffix_constraints

@pytest.mark.parametrize('name',['restart_suffix_stop58740','restart_suffix_roundoff_stop58740'])
def test_captured_restart_matches_the_executed_suffix_and_passes_full_check(name):
    d=json.loads((Path(__file__).parents[1]/'fixtures'/f'{name}.json').read_text())
    ego=Ego(**{k:np.array(v) if isinstance(v,list) else v for k,v in d['ego'].items()})
    route=Route(**{k:np.array(v) if k in ('center','left','right','polygon','speeds') else tuple(v) if isinstance(v,list) else v for k,v in d['route'].items()})
    env=SimpleNamespace(ego=ego,route=route,memory=PDMemory(**d['memory']),longitudinal_kp=10.)
    distances=np.asarray(d['distances'])
    def trajectory(xy):
        return Trajectory(SimpleNamespace(generated_tick=168,anchor_world_xy=ego.position,
            anchor_yaw=ego.yaw,anchor_velocity_world=ego.velocity,
            anchor_acceleration_world=ego.acceleration,xy_world=xy))
    with interpolation_scope(d['interpolation_method']):
        args=dict(extra_times=low_speed_constraint_times(ego,distances),coordinate_jerk_limit=None,
                  physical_limits=True,map_bounded_knots=True,road_moving_threshold=.01)
        with linear_candidate_scope():
            old=pd_corridor_lateral_profile(env,distances,**args)
        assert old is not None
        check=check_trajectory(trajectory(old),ego,route,[],env.memory,168,longitudinal_kp=10.)
        assert not check.valid and check.reason=='KINEMATIC_LIMIT'
        with stationary_suffix_scope(),linear_candidate_scope((15,False)):
            xy=pd_corridor_lateral_profile(env,distances,**args)
        assert xy is not None
        tr=trajectory(xy)
        assert tr.edited_indices[0]==15
        checked=check_trajectory(tr,ego,route,[],env.memory,168,longitudinal_kp=10.)
        assert checked.valid,checked
        # Scope leaves legacy experiments unchanged.
        with linear_candidate_scope():
            np.testing.assert_array_equal(pd_corridor_lateral_profile(env,distances,**args),old)

def test_unaligned_or_unscoped_model_has_no_extra_rows():
    ego=SimpleNamespace(position=np.array([6000.,1200.]))
    distances=np.linspace(.1,3,30)
    assert stationary_suffix_constraints(distances,ego)==([],[])
    with stationary_suffix_scope():
        assert stationary_suffix_constraints(distances,ego)==([],[])
        with linear_candidate_scope((15,False)):
            assert stationary_suffix_constraints(distances,ego) is None
