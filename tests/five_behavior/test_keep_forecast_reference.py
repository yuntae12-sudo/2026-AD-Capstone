from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.references.command_reference import CommandReference
from autonav.planning.references import longitudinal
from autonav.planning.references.sac_current_lane_progress import CurrentRouteView
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope


def environment(remaining=30.):
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-14.,0.]),velocity=np.array([8.,0.]))
    return NS(ego=ego,route=NS(center=np.array([[-100.,0.],[100.,0.]])),
        command=NS(draft=NS(maneuver=Maneuver.KEEP)),memory=PDMemory(),
        longitudinal_kp=10.,_check_objects=lambda:[rear],remaining=remaining)


def test_same_forecast_bounds_are_satisfied_without_changing_objective():
    e=environment();ref=CommandReference(None);ref.continuing=lambda _:False
    result=ref.make_distances(e,5.,0.,5.,5.,30.,16.)
    bounds=target_lane_progress_envelope(CurrentRouteView(e),30.)
    assert result is not None
    assert np.all(result>=bounds.minimum-1e-7) and np.all(result<=bounds.maximum+1e-7)
    assert ref.keep_forecast_bounds['desired_speed_mps']==5.
    assert ref.keep_forecast_bounds['requested_first_reference_mps']==5.


def test_impossible_rear_and_map_constraints_stay_infeasible():
    e=environment(10.);ref=CommandReference(None);ref.continuing=lambda _:False
    assert ref.make_distances(e,5.,0.,5.,5.,10.,16.) is None
    assert ref.keep_forecast_bounds['feasible'] is False


def test_follow_keeps_ordinary_profile_without_adding_keep_rear_constraints(monkeypatch):
    e=environment();e.command.draft.maneuver=Maneuver.FOLLOW
    ref=CommandReference(None);ref.continuing=lambda _:False
    ref.near_end_restart=lambda _:False
    ref.keep_forecast_bounds=dict(active=False)
    sentinel=object()
    monkeypatch.setattr(longitudinal,'pd_profile',lambda *args,**kw:sentinel)
    assert ref.make_distances(e,5.,0.,5.,5.,30.,16.) is sentinel
    assert ref.keep_forecast_bounds == dict(active=False)
