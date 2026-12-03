from types import SimpleNamespace as NS
import pytest
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_stop_approach import ConfiguredStopApproach


class Reference:
    active=True
    approach_deceleration_mps2=.45
    def center(self,e,token,original):
        if original=='raise':raise RuntimeError('checker failed')
        return original,dict(approach_deceleration_mps2=self.approach_deceleration_mps2)


@pytest.mark.parametrize('mode',list(Maneuver))
def test_only_stop_uses_environment_comfort_and_restores_reference(mode):
    base=Reference();wrapped=ConfiguredStopApproach(base)
    e=NS(command=NS(draft=NS(maneuver=mode)),settings={'stop_comfort_decel_mps2':2.})
    p,d=wrapped.center(e,None,'proposal')
    assert p=='proposal' and d['approach_deceleration_mps2']==(2. if mode==Maneuver.STOP else .45)
    assert base.approach_deceleration_mps2==.45
    assert 'approach_deceleration_mps2' not in vars(base)


def test_exception_restores_owned_override():
    base=Reference();base.approach_deceleration_mps2=.8
    e=NS(command=NS(draft=NS(maneuver=Maneuver.STOP)),settings={'stop_comfort_decel_mps2':2.})
    with pytest.raises(RuntimeError):ConfiguredStopApproach(base).center(e,None,'raise')
    assert base.approach_deceleration_mps2==.8
