from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.fan.sac_fan import FanGeometry
from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
import pytest


def setup(check):
    def proposal(xy,token,**kw):return NS(xy_world=xy,end=3.)
    e=NS(command=NS(draft=NS(maneuver=Maneuver.FOLLOW)),tick=0,
         ego=NS(yaw=0.,speed=1.),_check_objects=lambda:[],_trajectory=lambda p:p,
         proposal_from_world=proposal,_check=lambda p,objects:NS(valid=check(p.xy_world)))
    class Reference:
        active=True
        def residual_offset(self):return np.tile([1.,0.],(30,1))
        def center(self,e,token,original):
            return proposal(np.c_[np.arange(1,31)*.1,np.zeros(30)]+self.residual_offset(),token),{'active':True}
    ref=Reference();geo=FanGeometry(base_offsets_m=[0.,-.2,.2,-.4,.4,-.6,.6],speed_adaptive=False)
    return e,ref,geo


@pytest.mark.parametrize('mode',[Maneuver.FOLLOW,Maneuver.AVOID])
def test_follow_retains_original_when_only_a_lateral_candidate_passes(mode):
    e,r,g=setup(lambda xy:xy[-1,1]<-.25)
    e.command.draft.maneuver=mode
    expected,_=r.center(e,None,None)
    actual,info=StopResidualKinematics(r,modes=(mode,),fan_geometry=g).center(e,None,None)
    np.testing.assert_array_equal(actual.xy_world,expected.xy_world)
    assert info['residual_projection_scale']==1. and info['residual_projection_trials']==1
    assert info['residual_projection_checks']>1


@pytest.mark.parametrize('mode',[Maneuver.FOLLOW,Maneuver.AVOID])
def test_follow_search_preserves_direction_and_requires_one_of_seven_full_checks(mode):
    predicate=lambda xy:xy[-1,0]<=3.4 and xy[-1,1]<-.25
    e,r,g=setup(predicate)
    e.command.draft.maneuver=mode
    result,info=StopResidualKinematics(r,modes=(mode,),fan_geometry=g).center(e,None,None)
    scale=info['residual_projection_scale'];assert 0.<scale<=.4
    np.testing.assert_allclose(result.xy_world[:,0]-np.arange(1,31)*.1,scale)
    assert np.all(result.xy_world[:,1]==0.)
    paths,_=g.expand(result.xy_world,0.,1.)
    assert len(paths)==7 and any(predicate(xy) for xy in paths)
    assert info['residual_projection_scope']=='seven_fan_full_check'


@pytest.mark.parametrize('mode',[Maneuver.FOLLOW,Maneuver.AVOID])
def test_follow_does_not_invent_safe_result_when_even_zero_residual_fails(mode):
    e,r,g=setup(lambda xy:False);original,_=r.center(e,None,None)
    e.command.draft.maneuver=mode
    result,info=StopResidualKinematics(r,modes=(mode,),fan_geometry=g).center(e,None,None)
    np.testing.assert_array_equal(result.xy_world,original.xy_world)
    assert info['residual_projection_status']=='BASE_INFEASIBLE_ORIGINAL_RECHECKED'
    assert info['residual_projection_checks']==14


def test_avoid_safety_option_rejects_double_projection():
    import json
    from pathlib import Path
    from autonav.planning.references.sac_command_reference import command_selector
    cfg=json.loads(Path('configs/experiments/sac_fan_keep_follow_compare_20261201.json').read_text())
    cfg['avoid_residual_safety']='seven_fan_ray_search_v1'
    with pytest.raises(ValueError,match='replaces'):
        command_selector(cfg)
    del cfg['avoid_residual_kinematics']
    command_selector(cfg)
