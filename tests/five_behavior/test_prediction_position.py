from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.environment.womd_control.control import Ego
from autonav.environment.five_behavior.prediction_position import observed_rear_position_braking as estimate
from autonav.environment.five_behavior.prediction_window import observed_rear_braking_window


def fixture():
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-20.,0.]),velocity=np.array([6.,0.]))
    t=np.arange(-10,1)*.1
    v=np.c_[6.-2*t,np.zeros(11)]
    p=np.c_[-20.+6*t-t*t,np.zeros(11)]
    return ego,rear,v,p,np.ones(11,bool)


def test_constant_braking_is_translation_invariant_and_keeps_existing_cap():
    e,o,v,p,valid=fixture()
    assert estimate(e,o,v,p,valid)==pytest.approx(2.)
    assert estimate(e,o,v,p+np.array([1e6,-1e6]),valid)==pytest.approx(2.,abs=1e-7)
    t=np.arange(-10,1)*.1
    assert estimate(e,o,np.c_[6.-5*t,np.zeros(11)],np.c_[-20.+6*t-2.5*t*t,np.zeros(11)],valid)==pytest.approx(3.)


def test_velocity_noise_does_not_force_same_noise_on_position_fit():
    e,o,v,p,valid=fixture()
    v[:,0]+=np.array([0,.15,-.15,.1,-.1,0,.1,-.1,.15,-.15,0])
    new=estimate(e,o,v,p,valid);old=observed_rear_braking_window(e,o,v,valid)
    assert 0<old<new<=2.+1e-9


def test_position_cannot_create_braking_when_velocity_does_not_support_it():
    e,o,v,p,valid=fixture()
    assert estimate(e,o,v[::-1],p,valid)==0.
    assert estimate(e,replace(o,position=np.array([20.,0.])),v,p,valid)==0.
    valid[3]=False
    assert estimate(e,o,v,p,valid)==0.


def test_invalid_positions_fall_back_to_existing_observed_velocity_model():
    e,o,v,p,valid=fixture()
    assert estimate(e,o,v,p[:3],valid)==pytest.approx(observed_rear_braking_window(e,o,v,valid))
    p[0,0]=np.nan
    assert estimate(e,o,v,p,valid)==pytest.approx(observed_rear_braking_window(e,o,v,valid))


def test_environment_never_reads_future_position_or_velocity():
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    e,o,v,p,valid=fixture()
    history=NS(x=np.r_[p[:,0],np.full(9,100.)][None],y=np.zeros((1,20)),
               vel_x=np.r_[v[:,0],np.full(9,100.)][None],vel_y=np.zeros((1,20)),valid=np.ones((1,20),bool))
    env=NS(settings={'experimental_prediction':{'model':'observed_rear_position_braking_v5'}},
           frame=10,ego=e,_host_trajectory=history,_state=NS(object_metadata=NS(ids=np.array([370]))))
    before=FiveBehaviorEnvironment._prediction_objects(env,{370:o})[0]
    for a in [history.x,history.y,history.vel_x,history.vel_y]:a[:,11:]=np.nan
    history.valid[:,11:]=False
    after=FiveBehaviorEnvironment._prediction_objects(env,{370:o})[0]
    assert before.prediction_deceleration_mps2==pytest.approx(2.)
    assert before.prediction_deceleration_mps2==after.prediction_deceleration_mps2
    assert before.prediction_acceleration_mps2==after.prediction_acceleration_mps2==0.
