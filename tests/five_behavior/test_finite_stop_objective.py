import numpy as np
import pytest

from autonav.planning.references.sac_finite_stop_objective import finite_stop_acceleration


def test_zero_initial_acceleration_has_exact_finite_stop_integral():
    wanted, info = finite_stop_acceleration(1., 0., 1., 20., acceleration_limit=2.)
    assert info['duration_s'] == pytest.approx(2.)
    # v(t)=1-3(t/2)^2+2(t/2)^3: integrates to1m and reaches v=a=0 at2s.
    assert 1.+.1*wanted == pytest.approx(1.-3*.05**2+2*.05**3)
    assert info['peak_acceleration_mps2'] == pytest.approx(.75)
    assert info['peak_jerk_mps3'] == pytest.approx(1.5)


def test_nonzero_anchor_acceleration_preserves_integral_and_endpoint():
    speed, acceleration, distance = 1.5, -.4, 1.2
    wanted, info = finite_stop_acceleration(speed, acceleration, distance, 18.5, acceleration_limit=2.)
    assert wanted is not None
    T = info['duration_s']; b = -3*speed/T**2-2*acceleration/T; c = 2*speed/T**3+acceleration/T**2
    assert speed*T+.5*acceleration*T*T+b*T**3/3+c*T**4/4 == pytest.approx(distance)
    assert speed+acceleration*T+b*T*T+c*T**3 == pytest.approx(0., abs=1e-12)
    assert acceleration+2*b*T+3*c*T*T == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize('speed,acceleration,distance',[(0.,0.,1.),(1.,0.,0.),(1.,0.,-1.),(np.nan,0.,1.),(1.,-2.,10.)])
def test_unavailable_segment_does_not_invent_a_target(speed, acceleration, distance):
    wanted, info = finite_stop_acceleration(speed, acceleration, distance, 20., acceleration_limit=2.)
    assert wanted is None


def test_jerk_and_comfort_limits_are_not_relaxed():
    assert finite_stop_acceleration(1.,0.,1.,1.,acceleration_limit=2.)[0] is None
    assert finite_stop_acceleration(1.,0.,1.,20.,acceleration_limit=.5)[0] is None


def test_last_partial_tick_targets_rest_without_reversing():
    wanted, info = finite_stop_acceleration(.001,0.,.000025,20.,acceleration_limit=2.)
    assert info['duration_s'] == pytest.approx(.05)
    assert .001+.1*wanted == pytest.approx(0.,abs=1e-15)
