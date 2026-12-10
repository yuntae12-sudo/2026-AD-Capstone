"""A stopped future footprint must not rotate back to the current ego yaw."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.safety.types import CheckResult
from autonav.scenarios.road_geometry import box
from autonav.planning.interpolation import FIVE_POINT


@pytest.mark.parametrize('end,accepted',[(1.,True),(1.03,False)])
def test_stop_boundary_uses_continuous_heading_but_still_rejects_real_overshoot(monkeypatch,end,accepted):
    class BoundaryEnvironment(FiveBehaviorEnvironment):
        @property
        def ego(self):return self._ego
        def _map_stops(self):return []
    e=BoundaryEnvironment.__new__(BoundaryEnvironment)
    e._ego=Ego(np.zeros(2),np.zeros(2),np.zeros(2),True,.02,5.,2.)
    e.tick=0;e.memory=PDMemory();e.longitudinal_kp=10.
    e.settings=dict(stop_position_tolerance_m=1.,stop_line_margin_m=.5)
    e.route=NS(center=np.array([[0.,0.],[20.,0.]]),project_many=lambda p:(p[:,0],))
    e.command=NS(draft=NS(maneuver=Maneuver.STOP,target_pose_world=np.array([.01,0.,0.])))
    u=np.minimum(np.arange(1,31)*.1/2.,1.)
    x=end*(10*u**3-15*u**4+6*u**5)
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=e.ego.position,anchor_yaw=e.ego.yaw,
        anchor_velocity_world=e.ego.velocity,anchor_acceleration_world=e.ego.acceleration,
        xy_world=np.c_[x,np.zeros(30)]),interpolation_method=FIVE_POINT)
    assert np.linalg.norm(tr.evaluate(3.,1))<.01
    assert tr.yaw(3.)==pytest.approx(0.)
    # Legacy reference-boundary code rejected even the valid end=1.0 path.
    assert box(tr.evaluate(3.),e.ego.yaw,5.,2.)[:,0].max()>3.51
    # Isolate this extra command check; its real virtual-PD check still runs.
    monkeypatch.setattr(SACPlanningEnvironment,'_check',lambda *args:CheckResult(True,'OK'))
    checked=e._check(tr,[])
    assert checked.valid is accepted,checked
    if not accepted:assert checked.first_failure['constraint']=='reference_stop_boundary'
