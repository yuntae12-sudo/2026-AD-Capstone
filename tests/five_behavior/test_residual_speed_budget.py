from types import SimpleNamespace as NS
import numpy as np
import pytest

from autonav.contracts.planning import Maneuver
from autonav.planning.trajectory import Trajectory
from autonav.planning.references.sac_residual_speed import ResidualSpeedBudget
from autonav.planning.fan.configuration import command_selector


def fixture():
    velocity=np.array([6.,0.])
    def proposal(xy, token):
        return NS(xy_world=xy,generated_tick=0,anchor_world_xy=np.zeros(2),
                  anchor_velocity_world=velocity,anchor_acceleration_world=np.zeros(2),anchor_yaw=0.)
    e=NS(command=NS(draft=NS(maneuver=Maneuver.KEEP)),
         ego=NS(position=np.zeros(2)),route=NS(speed_limit=lambda p:6.7056),
         proposal_from_world=proposal,_trajectory=lambda p:Trajectory(p,interpolation_method='local_five_point_v1'))
    class Reference:
        active=True
        def desired_speed(self,*args):return 6.7056
        def residual_offset(self):
            t=np.arange(1,31)*.1
            return np.c_[.2*t**3/27,np.zeros(30)]
        def center(self,e,token,original):
            t=np.arange(1,31)*.1
            # Smooth acceleration from the measured anchor; terminal speed
            # equals desired speed before adding the independent residual.
            x=6*t+(self.desired_speed(e,None,None)-6)*(t**3/9-t**4/54)
            return proposal(np.c_[x,np.zeros(30)]+self.residual_offset(),token),{'active':True}
    return e,Reference()


def test_reserves_measured_residual_velocity_without_relaxing_limit_or_anchor():
    e,ref=fixture();before,_=ref.center(e,None,None)
    after,detail=ResidualSpeedBudget(ref).center(e,None,None)
    times=np.linspace(0,3,1501)
    speed=lambda p:np.linalg.norm(e._trajectory(p).evaluate(times,1),axis=1)
    assert max(speed(before))>e.route.speed_limit(None)
    assert max(speed(after))<=e.route.speed_limit(None)+1e-6
    np.testing.assert_allclose(e._trajectory(after).evaluate(0,1),[6.,0.])
    assert detail['residual_speed_budget_mps']>0
    assert ref.desired_speed(None,None,None)==6.7056


def test_other_modes_are_unchanged_and_reference_methods_restore_on_error():
    e,ref=fixture();e.command.draft.maneuver=Maneuver.STOP
    expected,_=ref.center(e,None,None);got,detail=ResidualSpeedBudget(ref).center(e,None,None)
    np.testing.assert_array_equal(got.xy_world,expected.xy_world)
    assert 'residual_speed_budget_mps' not in detail
    e.command.draft.maneuver=Maneuver.KEEP
    before=ref.residual_offset
    def fail(*args):raise RuntimeError('reference failure')
    ref.center=fail
    with pytest.raises(RuntimeError):ResidualSpeedBudget(ref).center(e,None,None)
    assert ref.residual_offset==before


def test_option_is_explicit_and_invalid_versions_are_rejected():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    original=json.loads((root/'configs/planning/command_fan.json').read_text())
    # Isolate the speed-budget wrapper using the same canonical generator.
    original={k:v for k,v in original.items() if k in ('total_candidates','lateral_offsets_m','low_speed_restart','road_margin_m','collision_margin_m','reward_ttc_threshold_s','command_reference','keep_progress_bounds')}
    assert not isinstance(command_selector(original).restart,ResidualSpeedBudget)
    assert isinstance(command_selector(dict(original,residual_speed_budget='sampled_derivative_v1')).restart,ResidualSpeedBudget)
    with pytest.raises(ValueError,match='unsupported residual'):
        command_selector(dict(original,residual_speed_budget='unknown'))
