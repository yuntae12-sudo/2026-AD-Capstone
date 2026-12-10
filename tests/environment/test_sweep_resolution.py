from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import _reference_kinematics, sweep_resolution_trial
from autonav.safety.types import CheckResult


def straight():
    return Trajectory(NS(xy_world=np.c_[np.arange(1,31)*.1,np.zeros(30)],
        generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
        anchor_velocity_world=np.array([1.,0.]),anchor_acceleration_world=np.zeros(2)))


def test_finer_scope_checks_required_samples_and_restores_default():
    trajectory=straight()
    assert _reference_kinematics(trajectory,0,37.6).reason=='UNRESOLVED_SWEEP'
    with sweep_resolution_trial():
        result=_reference_kinematics(trajectory,0,37.6)
        assert not isinstance(result,CheckResult)
        assert max(np.diff(result[0]))<=.1/52.6+1e-12
        assert _reference_kinematics(trajectory,0,100.).reason=='UNRESOLVED_SWEEP'
    assert _reference_kinematics(trajectory,0,37.6).reason=='UNRESOLVED_SWEEP'


def test_ordinary_sampling_identical_and_exception_restores_scope():
    trajectory=straight();before=_reference_kinematics(trajectory,0,5.)
    with pytest.raises(RuntimeError),sweep_resolution_trial():
        after=_reference_kinematics(trajectory,0,5.)
        for a,b in zip(before,after):np.testing.assert_array_equal(a,b)
        raise RuntimeError()
    assert _reference_kinematics(trajectory,0,37.6).reason=='UNRESOLVED_SWEEP'
    with pytest.raises(ValueError),sweep_resolution_trial(.003):pass
