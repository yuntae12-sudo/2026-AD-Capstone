from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_stop_feasibility import StopFeasibilityReference
from autonav.contracts.control import Ego, PDMemory


class Reference:
    active=True
    def map_end_reserve(self,e):return 1.05
    def goal_distance(self,e):return e.goal_distance
    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        return next_speed
    def center(self,e,token,original):
        return self.make_distances(e,5.,0.,e.desired,4.,e.goal_distance,16.),{}


def environment(goal=30.):
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-14.,0.]),velocity=np.array([8.,0.]))
    return NS(ego=ego,route=NS(center=np.array([[-100.,0.],[100.,0.]]),length=200.,speed_limit=lambda p:15.),
        _check_objects=lambda:[rear],command=NS(draft=NS(maneuver=Maneuver.STOP)),
        _map_stops=lambda:[(60.,np.array([60.,0.]),'signal:1')],stop_reasons={'traffic'},
        longitudinal_kp=10.,memory=PDMemory(),goal_distance=goal,desired=5.)


def test_farther_signal_does_not_disable_queue_rear_constraints():
    e=environment();base=Reference();original_method=base.make_distances
    p,d=StopFeasibilityReference(base).center(e,None,None)
    v=d['stop_feasibility_trial'];assert v['map_stop_present'] and v['rear_count']==1
    assert p is not None
    assert np.all(p>=np.array(v['minimum_m'])-1e-7)
    assert np.all(p<=np.array(v['maximum_m'])+1e-7)
    assert base.make_distances==original_method


def test_conflicting_rear_and_fixed_goal_are_not_relaxed():
    p,d=StopFeasibilityReference(Reference()).center(environment(10.),None,None)
    assert p is None and not d['stop_feasibility_trial']['feasible']
    assert d['stop_feasibility_trial']['maximum_goal_progress_m']==10.


def test_front_constraint_is_retained():
    e=environment();rear=e._check_objects()[0]
    front=replace(e.ego,position=np.array([25.,0.]),velocity=np.zeros(2))
    e._check_objects=lambda:[rear,front]
    p,d=StopFeasibilityReference(Reference()).center(e,None,None)
    v=d['stop_feasibility_trial'];assert v['front_count']==1
    assert p is not None and np.max(p)<=25.-4.-.35+1e-7


@pytest.mark.parametrize('mode',[Maneuver.KEEP,Maneuver.FOLLOW,Maneuver.MERGE,Maneuver.AVOID])
def test_other_behaviors_preserve_reference(mode):
    e=environment();e.command.draft.maneuver=mode;e.desired=0.
    p,d=StopFeasibilityReference(Reference()).center(e,None,None)
    assert p==4. and d=={}


def test_signal_stop_keeps_own_bound_and_rest_does_not_change_nonzero_objective():
    e=environment();e.stop_reasons={'signal:1'}
    wrapper=StopFeasibilityReference(Reference())
    assert wrapper.center(e,None,None)[0]==4.
    e.desired=0.
    assert wrapper.center(e,None,None)[0]==0.


def test_failed_solve_restores_reference_method():
    e=environment();base=Reference();before=base.make_distances
    def broken():raise RuntimeError('missing observation')
    e._check_objects=broken
    with pytest.raises(RuntimeError):StopFeasibilityReference(base).center(e,None,None)
    assert base.make_distances==before


@pytest.mark.parametrize('reasons',[{'sign:149'},{'signal:1'},{'traffic','signal:1'}])
@pytest.mark.parametrize('rest',[True,False])
def test_traffic_only_preserves_map_stop_entire_reference_and_objective(reasons,rest):
    e=environment();e.stop_reasons=reasons;e.desired=0.
    base=Reference();original=base.make_distances
    p,d=StopFeasibilityReference(base,traffic_only=True,rest=rest).center(e,None,None)
    assert p==4. and d=={} and base.make_distances==original


@pytest.mark.parametrize('configuration,finite',[
    ('traffic_progress_pd_v3',False),
    ('traffic_progress_finite_stop_v4',True)])
def test_pd_objective_option_keeps_traffic_scope_and_does_not_force_rest(configuration,finite):
    import json
    from pathlib import Path
    from autonav.planning.fan.configuration import command_selector
    path=Path(__file__).parents[2]/'configs/planning/command_fan.json'
    config=json.loads(path.read_text());config['stop_feasibility']=configuration
    selector=command_selector(config)
    wrapper=selector.restart
    while not isinstance(wrapper,StopFeasibilityReference):
        wrapper=wrapper.reference
    assert wrapper.progress and wrapper.traffic_only and not wrapper.rest
    assert wrapper.finite_stop is finite
    e=environment();e.desired=0.;e.stop_reasons={'signal:1'}
    # Use the same configured wrapper around a bounded stub, so map STOP
    # cannot silently acquire the traffic-specific progress transform.
    wrapper.reference=Reference()
    assert wrapper.center(e,None,None)==(4.,{})
