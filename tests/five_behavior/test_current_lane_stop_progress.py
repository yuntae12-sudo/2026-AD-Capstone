from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import Ego, PDMemory
from autonav.planning.references.sac_current_lane_progress import CurrentLaneProgress


class Reference:
    active = True
    def make_distances(self, *args):
        return 'legacy'
    def center(self, e, token, original):
        return self.make_distances(e, 5., 0., 5., 5., e.remaining, 16.), {}


def environment(remaining=30., rear=True):
    ego = Ego(np.zeros(2), np.array([5., 0.]), np.zeros(2), True, 0., 4., 2.)
    actor = replace(ego, position=np.array([-14., 0.]), velocity=np.array([8., 0.]))
    return NS(ego=ego, route=NS(center=np.array([[-100., 0.], [100., 0.]]),
        speed_limit=lambda p: 15.), _check_objects=lambda: [actor] if rear else [],
        command=NS(draft=NS(maneuver=Maneuver.STOP)), memory=PDMemory(),
        longitudinal_kp=10., remaining=remaining)


def test_stop_opt_in_leaves_room_for_rear_but_keeps_goal_bound():
    e = environment(); base = Reference()
    assert CurrentLaneProgress(base).center(e, None, None)[0] == 'legacy'
    profile, evidence = CurrentLaneProgress(base, include_stop=True).center(e, None, None)
    assert profile is not None
    assert np.all(profile >= np.array(evidence['current_lane_progress_trial']['minimum_m']) - 1e-7)
    assert np.all(profile <= e.remaining + 1e-7)
    assert base.make_distances() == 'legacy'


def test_stop_rear_conflict_does_not_move_stop_goal():
    profile, detail = CurrentLaneProgress(Reference(), include_stop=True).center(environment(10.), None, None)
    assert profile is None
    assert not detail['current_lane_progress_trial']['feasible']


def test_stop_without_rear_keeps_existing_reference():
    profile, detail = CurrentLaneProgress(Reference(), include_stop=True).center(environment(rear=False), None, None)
    assert profile == 'legacy'
    assert detail['current_lane_progress_trial'] == {}


def test_balanced_stop_moves_earlier_without_relaxing_front_or_rear_bounds():
    e=environment();rear=e._check_objects()[0]
    front=replace(e.ego,position=np.array([25.,0.]),velocity=np.zeros(2))
    e._check_objects=lambda:[front,rear]
    _,old=CurrentLaneProgress(Reference(),include_stop=True).center(e,None,None)
    profile,new=CurrentLaneProgress(Reference(),include_stop=True,balance_stop_clearance=True).center(e,None,None)
    a=old['current_lane_progress_trial'];b=new['current_lane_progress_trial']
    assert profile is not None and b['requested_first_reference_mps']>a['requested_first_reference_mps']
    assert b['minimum_m']==a['minimum_m'] and b['maximum_m']==a['maximum_m']
    assert np.all(profile>=np.array(b['minimum_m'])-1e-7)
    assert np.all(profile<=np.array(b['maximum_m'])+1e-7)
    # A contradictory STOP destination still makes the profile infeasible.
    e.remaining=10.
    profile,_=CurrentLaneProgress(Reference(),include_stop=True,balance_stop_clearance=True).center(e,None,None)
    assert profile is None


def test_balanced_objective_is_not_used_for_keep_or_without_front():
    e=environment()
    _,d=CurrentLaneProgress(Reference(),include_stop=True,balance_stop_clearance=True).center(e,None,None)
    assert d['current_lane_progress_trial']['balanced_terminal_clearance_m'] is None
    e.command.draft.maneuver=Maneuver.KEEP
    rear=e._check_objects()[0];front=replace(e.ego,position=np.array([25.,0.]),velocity=np.zeros(2))
    e._check_objects=lambda:[front,rear]
    _,d=CurrentLaneProgress(Reference(),include_stop=True,balance_stop_clearance=True).center(e,None,None)
    assert d['current_lane_progress_trial']['balanced_terminal_clearance_m'] is None
