from dataclasses import replace
import numpy as np
from autonav.environment.womd_control.control import Ego
from autonav.environment.five_behavior.prediction_acceleration import observed_rear_acceleration_window as estimate


def test_acceleration_uses_past_trend_and_rejects_stale_or_invalid_history():
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-20.,0.]),velocity=np.array([6.,0.]))
    history=np.c_[np.linspace(5.,6.,11),np.zeros(11)]
    assert abs(estimate(ego,rear,history,[True]*11)-1.)<1e-12
    assert estimate(ego,replace(rear,position=np.array([20.,0.])),history,[True]*11)==0
    assert estimate(ego,rear,history,[False]+[True]*10)==0
    assert estimate(ego,rear,history[:6],[True]*6)==0
    assert estimate(ego,rear,history[::-1],[True]*11)==0
    assert estimate(ego,rear,np.c_[np.full(11,6.),np.zeros(11)],[True]*11)==0
    # An older rising trend does not persist after the recent speed decreases.
    history[:,0]=[4.,4.5,5.,5.5,6.,6.5,7.,7.5,7.,6.8,6.6]
    assert estimate(ego,rear,history,[True]*11)==0


def test_accelerating_forecast_and_sweep_bound_leave_cv_and_braking_intact():
    from autonav.environment.womd_control.control import SceneObjects
    import pytest
    actor=Ego(np.array([2.,3.]),np.array([2.,0.]),np.zeros(2),True,0.,4.,2.)
    scene=SceneObjects([actor,replace(actor,prediction_deceleration_mps2=1.),
                       replace(actor,prediction_acceleration_mps2=1.)])
    np.testing.assert_allclose(scene.positions_at(3.),[[8.,3.],[4.,3.],[12.5,3.]])
    assert scene.max_speed_at(3.)==5.
    assert SceneObjects([actor]).max_speed_at(3.)==2.
    assert SceneObjects([]).max_speed_at(3.)==0.
    with pytest.raises(ValueError):
        SceneObjects([replace(actor,prediction_acceleration_mps2=-1.)])
    with pytest.raises(ValueError):
        SceneObjects([replace(actor,prediction_acceleration_mps2=1.,prediction_deceleration_mps2=1.)])


def test_environment_estimator_cannot_read_unobserved_future_velocity():
    from types import SimpleNamespace as NS
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-20.,0.]),velocity=np.array([6.,0.]))
    vx=np.r_[np.linspace(5.,6.,11),np.full(9,100.)][None]
    history=NS(vel_x=vx,vel_y=np.zeros((1,20)),valid=np.ones((1,20),dtype=bool))
    env=NS(settings={'experimental_prediction':{'model':'observed_rear_motion_window_v4'}},frame=10,
           ego=ego,_host_trajectory=history,_state=NS(object_metadata=NS(ids=np.array([488]))))
    before=FiveBehaviorEnvironment._prediction_objects(env,{488:rear})[0]
    history.vel_x[:,11:]=-1000.
    after=FiveBehaviorEnvironment._prediction_objects(env,{488:rear})[0]
    assert abs(before.prediction_acceleration_mps2-1.)<1e-12
    assert before.prediction_acceleration_mps2==after.prediction_acceleration_mps2
    assert before.prediction_deceleration_mps2==after.prediction_deceleration_mps2==0.
