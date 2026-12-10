from types import SimpleNamespace as NS
from autonav.contracts.planning import Maneuver
from autonav.training.sac.diagnostic_supplier import moving_lead_follow_supplier


def test_moving_traffic_uses_follow_but_signal_and_stationary_stop_stay_priority():
    chosen=[]
    lead=NS(speed=9.)
    reason=['traffic']
    e=NS(settings={'stop_speed_tolerance_mps':.2},_objects=lambda:{7:lead},
         candidates=lambda:{Maneuver.STOP:(None,None,reason[0]),Maneuver.FOLLOW:(NS(target_agent_id=7),None,None)},
         select=lambda mode,token:(chosen.append(mode) or NS(accepted=True),'boundary'))
    b=NS(token='token',ppo_observation=NS(action_mask=[True,True,False,False,True]))
    supplier=moving_lead_follow_supplier(Maneuver.KEEP)
    assert supplier(e,b)=='boundary' and chosen[-1]==Maneuver.FOLLOW
    reason[0]='signal:123';supplier(e,b)
    assert chosen[-1]==Maneuver.STOP
    reason[0]='traffic';lead.speed=0.;supplier(e,b)
    assert chosen[-1]==Maneuver.STOP
    lead.speed=9.;moving_lead_follow_supplier(Maneuver.STOP)(e,b)
    assert chosen[-1]==Maneuver.STOP
