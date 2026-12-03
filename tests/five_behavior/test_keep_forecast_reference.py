from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import Ego, PDMemory
from autonav.planning.references.sac_keep_forecast_reference import KeepForecastReference
from autonav.planning.references.sac_predictive_avoid_reference import MapBoundedAvoidReference
from autonav.planning.references.sac_current_lane_progress import CurrentRouteView
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope


def environment(remaining=30.):
    ego=Ego(np.zeros(2),np.array([5.,0.]),np.zeros(2),True,0.,4.,2.)
    rear=replace(ego,position=np.array([-14.,0.]),velocity=np.array([8.,0.]))
    return NS(ego=ego,route=NS(center=np.array([[-100.,0.],[100.,0.]])),
        command=NS(draft=NS(maneuver=Maneuver.KEEP)),memory=PDMemory(),
        longitudinal_kp=10.,_check_objects=lambda:[rear],remaining=remaining)


def test_same_forecast_bounds_are_satisfied_without_changing_objective():
    e=environment();ref=KeepForecastReference(None);ref.continuing=lambda _:False
    result=ref.make_distances(e,5.,0.,5.,5.,30.,16.)
    bounds=target_lane_progress_envelope(CurrentRouteView(e),30.)
    assert result is not None
    assert np.all(result>=bounds.minimum-1e-7) and np.all(result<=bounds.maximum+1e-7)
    assert ref.keep_forecast_bounds['desired_speed_mps']==5.
    assert ref.keep_forecast_bounds['requested_first_reference_mps']==5.


def test_impossible_rear_and_map_constraints_stay_infeasible():
    e=environment(10.);ref=KeepForecastReference(None);ref.continuing=lambda _:False
    assert ref.make_distances(e,5.,0.,5.,5.,10.,16.) is None
    assert ref.keep_forecast_bounds['feasible'] is False


@pytest.mark.parametrize('mode,continuing,no_rear',[
    (Maneuver.FOLLOW,False,False),(Maneuver.STOP,False,False),
    (Maneuver.AVOID,False,False),(Maneuver.MERGE,False,False),
    (Maneuver.KEEP,True,False),(Maneuver.KEEP,False,True)])
def test_other_modes_post_lateral_and_no_rear_preserve_existing_generator(monkeypatch,mode,continuing,no_rear):
    e=environment();e.command.draft.maneuver=mode
    if no_rear:e._check_objects=lambda:[]
    ref=KeepForecastReference(None);ref.continuing=lambda _:continuing
    sentinel=object()
    monkeypatch.setattr(MapBoundedAvoidReference,'make_distances',lambda *args:sentinel)
    assert ref.make_distances(e,5.,0.,5.,5.,30.,16.) is sentinel
