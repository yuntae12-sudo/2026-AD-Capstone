from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import Ego
from autonav.environment.five_behavior.prediction_velocity import observed_rear_position_velocity as fit


def fixture():
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),False,0.,4.,2.)
    rear=replace(ego,position=np.array([-20.,0.]),velocity=np.array([8.,-.4]))
    times=np.arange(-10,1)*.1
    positions=rear.position+times[:,None]*np.array([5.,.1])
    return ego,rear,positions,np.ones(11,bool)


def test_rear_linear_fit_keeps_current_pose_and_is_translation_invariant():
    e,o,p,v=fixture();np.testing.assert_allclose(fit(e,o,p,v),[5.,.1],atol=1e-12)
    delta=np.array([1e6,-1e6])
    np.testing.assert_allclose(fit(replace(e,position=e.position+delta),replace(o,position=o.position+delta),p+delta,v),[5.,.1],atol=1e-8)
    np.testing.assert_array_equal(o.velocity,[8.,-.4]);np.testing.assert_array_equal(o.position,[-20.,0.])


def test_front_missing_history_and_cached_target_keep_observed_velocity():
    e,o,p,v=fixture()
    np.testing.assert_array_equal(fit(e,replace(o,position=np.array([20.,0.])),p,v),o.velocity)
    np.testing.assert_array_equal(fit(e,o,p[:-1],v[:-1]),o.velocity)
    v[3]=False;np.testing.assert_array_equal(fit(e,o,p,v),o.velocity)
    v[:]=True;p[0,0]=np.nan;np.testing.assert_array_equal(fit(e,o,p,v),o.velocity)
    e,o,p,v=fixture();np.testing.assert_array_equal(fit(e,replace(o,position=o.position+1.),p,v),o.velocity)


def test_environment_uses_only_observed_window_and_only_keep():
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    e,o,p,valid=fixture()
    history=NS(x=np.r_[p[:,0],np.ones(9)*999][None],y=np.r_[p[:,1],np.ones(9)*999][None],
        vel_x=np.ones((1,20))*8.,vel_y=np.ones((1,20))*(-.4),valid=np.ones((1,20),bool))
    env=NS(settings={'experimental_prediction':{'model':'observed_rear_braking_window_v3'},
        'experimental_prediction_velocity':{'model':'observed_rear_position_linear_v1'}},frame=10,ego=e,
        command=NS(draft=NS(maneuver=Maneuver.KEEP)),_host_trajectory=history,
        _state=NS(object_metadata=NS(ids=np.array([370]))))
    before=FiveBehaviorEnvironment._prediction_objects(env,{370:o})[0]
    for a in [history.x,history.y,history.vel_x,history.vel_y]:a[:,11:]=np.nan
    history.valid[:,11:]=False
    after=FiveBehaviorEnvironment._prediction_objects(env,{370:o})[0]
    np.testing.assert_allclose(before.velocity,[5.,.1],atol=1e-12)
    np.testing.assert_array_equal(before.velocity,after.velocity)
    env.command.draft.maneuver=Maneuver.FOLLOW
    np.testing.assert_array_equal(FiveBehaviorEnvironment._prediction_objects(env,{370:o})[0].velocity,o.velocity)
