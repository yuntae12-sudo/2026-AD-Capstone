from dataclasses import replace
import numpy as np
from autonav.contracts.control import Ego
from autonav.safety.trajectory import SceneObjects
from autonav.environment.five_behavior.prediction import observed_rear_deceleration


def test_only_consistent_observed_rear_braking_changes_prediction():
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-12.,0.]),velocity=np.array([6.,0.]))
    history=np.array([[6.4,0.],[6.2,0.],[6.,0.]])
    braking=observed_rear_deceleration(ego,rear,history,[True]*3)
    assert abs(braking-1.)<1e-10
    for other,vs,valid in [(replace(rear,position=np.array([12.,0.])),history,[True]*3),
            (rear,history[::-1],[True]*3),(rear,history,[False,True,True]),
            (rear,np.array([[6.4,.2],[6.2,0.],[6.,0.]]),[True]*3)]:
        assert observed_rear_deceleration(ego,other,vs,valid)==0.


def test_rear_forecast_never_reverses_and_cv_is_unchanged_by_default():
    o=Ego(np.array([2.,3.]),np.array([2.,0.]),np.zeros(2),True,0.,4.,2.)
    cv=SceneObjects([o]);braking=SceneObjects([replace(o,prediction_deceleration_mps2=1.)])
    np.testing.assert_array_equal(cv.positions_at(3.),[[8.,3.]])
    np.testing.assert_allclose(braking.positions_at(1.),[[3.5,3.]])
    np.testing.assert_allclose(braking.positions_at(2.),[[4.,3.]])
    np.testing.assert_allclose(braking.positions_at(10.),[[4.,3.]])
    # Front/unqualified actors remain CV even in a mixed scene.
    mixed=SceneObjects([o,replace(o,prediction_deceleration_mps2=1.)])
    np.testing.assert_allclose(mixed.positions_at(3.),[[8.,3.],[4.,3.]])


def test_braking_trend_tolerates_velocity_noise_but_rejects_acceleration():
    from autonav.environment.five_behavior.prediction_trend import observed_rear_braking_trend
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    speeds=np.array([7.3733,7.3534,7.4467,6.8651,6.7285,6.7335])
    rear=replace(ego,position=np.array([-12.,0.]),velocity=np.array([speeds[-1],0.]))
    history=np.c_[speeds,np.zeros(6)]
    assert .7<observed_rear_braking_trend(ego,rear,history,[True]*6)<.9
    assert observed_rear_braking_trend(ego,rear,history[::-1],[True]*6)==0.
    assert observed_rear_braking_trend(ego,rear,history,[False]+[True]*5)==0.


def test_one_second_braking_window_drops_stale_braking_and_missing_history():
    from autonav.environment.five_behavior.prediction_window import observed_rear_braking_window
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-12.,0.]),velocity=np.array([5.,0.]))
    history=np.c_[np.linspace(7.,5.,11),np.zeros(11)]
    assert abs(observed_rear_braking_window(ego,rear,history,[True]*11)-2.)<1e-10
    assert observed_rear_braking_window(ego,rear,history,[False]+[True]*10)==0.
    assert observed_rear_braking_window(ego,rear,history[:6],[True]*6)==0.
    # The full window still trends down, but the latest averages accelerate.
    history[:,0]=[8.,7.5,7.,6.5,6.,5.,5.,5.,5.5,5.6,5.7]
    assert observed_rear_braking_window(ego,rear,history,[True]*11)==0.
    front=replace(rear,position=np.array([12.,0.]))
    assert observed_rear_braking_window(ego,front,history,[True]*11)==0.
