from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.trajectory import Trajectory
from autonav.safety.types import CheckResult
from autonav.safety.trajectory import _reference_kinematics
from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
import pytest


@pytest.mark.parametrize('mode', [Maneuver.STOP, Maneuver.AVOID, Maneuver.KEEP])
def test_projection_retains_valid_measured_anchor_and_checks_selected_residual(mode):
    def proposal(xy,token,**kwargs):
        return NS(xy_world=xy,generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
                  anchor_velocity_world=np.array([1.,0.]),anchor_acceleration_world=np.zeros(2))
    e=NS(command=NS(draft=NS(maneuver=mode)),tick=0,_check_objects=lambda:[],
         proposal_from_world=proposal,_trajectory=lambda p:Trajectory(p,interpolation_method='local_five_point_v1'))
    class Reference:
        active=True;calls=0
        def residual_offset(self):
            t=np.arange(1,31)*.1;return np.c_[np.zeros(30),5*t**3]
        def center(self,e,token,original):
            self.calls+=1;t=np.arange(1,31)*.1
            return proposal(np.c_[t,np.zeros(30)]+self.residual_offset(),token),{'active':True}
    ref=Reference();bad,_=ref.center(e,None,None)
    assert isinstance(_reference_kinematics(e._trajectory(bad),0),CheckResult)
    ref.calls=0;good,detail=StopResidualKinematics(ref,modes=(mode,)).center(e,None,None)
    assert ref.calls==1 and 0<detail['residual_projection_scale']<1
    assert not isinstance(_reference_kinematics(e._trajectory(good),0),CheckResult)
    np.testing.assert_allclose(e._trajectory(good).evaluate(0,1),[1,0])
    np.testing.assert_allclose(good.xy_world[:,1],bad.xy_world[:,1]*detail['residual_projection_scale'])
    e.command.draft.maneuver=Maneuver.MERGE
    unchanged,_=StopResidualKinematics(ref,modes=(mode,)).center(e,None,None)
    np.testing.assert_array_equal(unchanged.xy_world,bad.xy_world)
