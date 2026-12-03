import numpy as np
import pytest

from autonav.planning.fan.sac_fan import FanGeometry
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.environment.womd_control.control import Trajectory
from autonav.training.sac.policy import proposal_from_action
from tests.environment.test_womd_control import scene


def test_default_preserves_original_seven_geometries():
    center=np.arange(60,dtype=float).reshape(30,2)
    yaw=.7
    paths,definition=FanGeometry().expand(center,yaw,2.)
    q=np.arange(1,31)/30
    normal=np.array([-np.sin(yaw),np.cos(yaw)])
    for path,offset in zip(paths,definition['lateral_offsets_m']):
        np.testing.assert_array_equal(path,center+offset*(10*q**3-15*q**4+6*q**5)[:,None]*normal)
    np.testing.assert_array_equal(center,np.arange(60).reshape(30,2))


def test_speed_adaptive_width_and_bias_preserve_center_and_high_speed():
    geometry=FanGeometry(speed_adaptive=True,acceleration_bias_mps2=(0,.1,.1,.1,.1,.1,.1))
    center=np.c_[np.arange(1,31)*.2,np.zeros(30)]
    low,definition=geometry.expand(center,0.,2.)
    assert len(low)==7 and definition['lateral_offsets_m']==[0.,-.05,.05,-.1,.1,-.15,.15]
    np.testing.assert_array_equal(low[0],center)
    assert low[1,-1,0]==pytest.approx(center[-1,0]+.45)
    fast,_=geometry.expand(center,0.,5.)
    old,_=FanGeometry().expand(center,0.,5.)
    np.testing.assert_array_equal(fast,old)


def test_low_speed_alternative_passes_same_full_checker_without_relaxing_limits():
    proto=scene()
    for track_index,offset in [(0,0.),(1,80.)]:
        for tick,state in enumerate(proto.tracks[track_index].states):
            state.center_x=offset+.2*tick;state.velocity_x=2.;state.velocity_y=0.
    e=SACPlanningEnvironment();e.reset(proto)
    original=proposal_from_action(e,e.token,np.zeros((30,2)))
    old,_=FanGeometry().expand(original.xy_world,0.,2.)
    old_check=e._check(Trajectory(e.proposal_from_world(old[1],e.token)),e._check_objects())
    assert not old_check.valid and 'curvature_rate' in old_check.violations
    new,_=FanGeometry(speed_adaptive=True,acceleration_bias_mps2=(0,.1,.1,.1,.1,.1,.1)).expand(original.xy_world,0.,2.)
    check=e._check(Trajectory(e.proposal_from_world(new[1],e.token)),e._check_objects())
    assert check.valid,check


@pytest.mark.parametrize('kwargs',[dict(base_offsets_m=(0,-.2,.2)),dict(shape='linear'),
                                   dict(minimum_scale=0),dict(reference_speed_mps=0),
                                   dict(acceleration_bias_mps2=(.1,)*7)])
def test_rejects_invalid_candidate_definition(kwargs):
    with pytest.raises(ValueError):FanGeometry(**kwargs)
