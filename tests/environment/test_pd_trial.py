"""Common-controller trial must agree with its planner and virtual rollout."""
import json
from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.planning.references.sac_pd_reference import pd_reference_speed
from autonav.planning.references.sac_pd_reference_v11 import pd_response_matrices


@pytest.mark.parametrize('gain',[6.,10.])
def test_actual_pd_matches_affine_prediction_with_trial_gain(gain):
    ego=Ego(np.zeros(2),np.array([3.,0.]),np.zeros(2),True,0.,4.,2.)
    memory=PDMemory(previous_e_v=.02,filtered_de_v=-.03,errors_valid=True)
    t=np.arange(1,31)*.1
    distances=3*t+.1*t*t
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=ego.position,anchor_yaw=0.,
        anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,
        xy_world=np.c_[distances,np.zeros(30)]))
    matrices=pd_response_matrices(3.,memory,longitudinal_kp=gain)
    predicted=[m@np.r_[1.,distances] for m in matrices]
    actual=[]
    for tick in range(30):
        control,memory=pd_control(tr,ego,memory,tick,longitudinal_kp=gain)
        assert not control.saturated
        ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
        actual.append([ego.position[0],ego.speed,control.acceleration_mps2])
    np.testing.assert_allclose(actual,np.array(predicted).T,atol=1e-10)


@pytest.mark.parametrize('valid',[False,True])
def test_inverse_uses_same_gain_as_actual_controller(valid):
    memory=PDMemory(previous_e_v=-.1,filtered_de_v=.2,last_a=-1.,errors_valid=valid)
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    v=pd_reference_speed(5.,-2.,memory,longitudinal_kp=10.)
    tr=NS(end=3.,evaluate=lambda time,derivative=0:np.array([v,0.]) if derivative else np.array([v*time,0.]),yaw=lambda time:0.)
    control,_=pd_control(tr,ego,memory,0,longitudinal_kp=10.)
    assert control.acceleration_mps2==pytest.approx(-2.)


def test_trial_requires_explicit_status_and_default_is_unchanged(tmp_path):
    default=FiveBehaviorEnvironment()
    assert default.longitudinal_kp==6.
    config=dict(default.settings,experimental_pd={'longitudinal_kp':10.})
    path=tmp_path/'env.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='comparison-only'):FiveBehaviorEnvironment(path)
    config['experimental_pd']['status']='COMPARISON_ONLY_NOT_ADOPTED'
    path.write_text(json.dumps(config))
    assert FiveBehaviorEnvironment(path).longitudinal_kp==10.
