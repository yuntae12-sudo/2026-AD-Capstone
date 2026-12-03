"""Compare interpolation mathematics and scoped execution, not only source shape."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.planning.trajectory import Trajectory
from autonav.contracts.control import PDMemory, Ego
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.planning.interpolation import BASELINE, FIVE_POINT, interpolation_scope, current_interpolation
from autonav.planning.fan.sac_fan_restart import _profile_matrices
from autonav.planning.references.sac_pd_reference import subdivided_bounds
from autonav.planning.references.sac_pd_reference_v11 import pd_response_matrices
from autonav.planning.references.sac_lateral_profile import _lateral_matrices


def cubic_proposal(origin=(0., 0.)):
    t=np.arange(1,31)*.1
    return NS(generated_tick=0,anchor_world_xy=np.array(origin),anchor_yaw=0.,
        anchor_velocity_world=np.array([8.,0.]),anchor_acceleration_world=np.zeros(2),
        xy_world=np.array(origin)+np.c_[8*t-.5*t**3,np.zeros(30)])


def test_constant_jerk_is_not_amplified_and_original_waypoints_are_preserved():
    proposal=cubic_proposal()
    original=Trajectory(proposal)
    trial=Trajectory(proposal,interpolation_method=FIVE_POINT)
    times=np.arange(.1,2.,.001)
    assert np.max(abs(original.evaluate(times,3)[:,0]))==pytest.approx(27.)
    np.testing.assert_allclose(trial.evaluate(times,3)[:,0],-3.,atol=1e-8)
    np.testing.assert_allclose(trial.evaluate(np.arange(1,31)*.1),proposal.xy_world,atol=1e-12)
    np.testing.assert_array_equal(trial.evaluate(0,1),proposal.anchor_velocity_world)
    np.testing.assert_array_equal(trial.evaluate(0,2),proposal.anchor_acceleration_world)
    for derivative in (0,1,2):
        boundaries=np.arange(1,30)*.1
        np.testing.assert_allclose(trial.evaluate(boundaries-1e-9,derivative),
                                   trial.evaluate(boundaries+1e-9,derivative),atol=2e-7)


def test_world_translation_preserves_trial_derivatives():
    a=Trajectory(cubic_proposal(),interpolation_method=FIVE_POINT)
    b=Trajectory(cubic_proposal((-1570.,4737.)),interpolation_method=FIVE_POINT)
    times=np.linspace(0,3,301)
    for derivative in (1,2,3):
        np.testing.assert_allclose(a.evaluate(times,derivative),b.evaluate(times,derivative),atol=2e-8)


def test_scoped_versions_and_cached_models_do_not_contaminate_each_other():
    baseline=(_profile_matrices().copy(),subdivided_bounds()[0].copy(),_lateral_matrices()[1][0].copy())
    with pytest.raises(RuntimeError):
        with interpolation_scope(FIVE_POINT):
            assert current_interpolation()==FIVE_POINT
            assert Trajectory(cubic_proposal()).interpolation_method==FIVE_POINT
            changed=(_profile_matrices(),subdivided_bounds()[0],_lateral_matrices()[1][0])
            assert all(not np.allclose(a,b) for a,b in zip(baseline,changed))
            raise RuntimeError('restore after failed candidate')
    assert current_interpolation()==BASELINE
    restored=(_profile_matrices(),subdivided_bounds()[0],_lateral_matrices()[1][0])
    for a,b in zip(baseline,restored):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('method',[BASELINE,FIVE_POINT])
def test_linear_pd_model_matches_executed_common_pd(method):
    t=np.arange(1,31)*.1;knots=4*t+.1*t*t
    p=NS(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
        anchor_velocity_world=np.array([4.,0.]),anchor_acceleration_world=np.array([.2,0.]),
        xy_world=np.c_[knots,np.zeros(30)])
    with interpolation_scope(method):
        tr=Trajectory(p);positions,velocities,accelerations=pd_response_matrices(4.,PDMemory(),longitudinal_kp=10.)
    ego=Ego(np.zeros(2),np.array([4.,0.]),np.array([.2,0.]),True,0.,4.,2.)
    memory=PDMemory();actual=[]
    for tick in range(30):
        control,memory=pd_control(tr,ego,memory,tick,longitudinal_kp=10.)
        assert not control.saturated
        ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
        actual.append([ego.position[0],ego.speed,control.acceleration_mps2])
    predicted=np.array([m[:,0]+m[:,1:]@knots for m in [positions,velocities,accelerations]]).T
    np.testing.assert_allclose(actual,predicted,atol=1e-9)


def test_environment_rejects_mixed_interpolants_before_checking_scene():
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.contracts.planning import ContractError
    e=SACPlanningEnvironment();e.interpolation_method=FIVE_POINT
    with pytest.raises(ContractError,match='INTERPOLATION_VERSION_MISMATCH'):
        e._check(Trajectory(cubic_proposal()),[])
    assert e._trajectory(cubic_proposal()).interpolation_method==FIVE_POINT
