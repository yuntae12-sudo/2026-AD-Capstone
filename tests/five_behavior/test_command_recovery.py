"""Recovery is explicit, preserves anchors/residuals, and cannot waive checks."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.planning.fan.configuration import command_selector
from autonav.environment.five_behavior.geometry import LaneChangeCorridor
from autonav.scenarios.road_geometry import Route


def route(left,right,lid):
    center=np.array([[0.,float(lid)],[10.,float(lid)]])
    return Route(str(lid),(lid,),center,np.array(left),np.array(right),
                 np.r_[left,right[::-1]],np.array([10.,10.]),1.,9.,(50,))


def test_shared_raw_boundary_prevents_resampling_holes_without_expanding_outer_road():
    # Different samples connect chords on opposite sides of the same bent paint.
    raw=np.array([[0.,0.],[2.,.2],[5.,-.15],[8.,.1],[10.,0.]])
    top=np.array([[0.,3.],[10.,3.]])
    bottom=np.array([[0.,-3.],[10.,-3.]])
    a=route(top,raw[[0,1,3,4]],1)
    b=route(raw[[0,2,4]],bottom,2)
    from shapely.geometry import Polygon
    original=Polygon(a.polygon).union(Polygon(b.polygon))
    corrected=LaneChangeCorridor(a,b,[raw])
    assert original.area<60.
    assert len(corrected.area.interiors)==0
    assert corrected.area.area==pytest.approx(60.)
    assert corrected.contains(np.array([5.,0.]),0.,2.,2.,.1)
    assert not corrected.contains(np.array([5.,2.5]),0.,2.,2.,.1)
    # Without identified common raw geometry, genuine holes remain forbidden.
    assert not original.equals(corrected.area)


def test_unrelated_boundary_cannot_fill_a_missing_median():
    from autonav.scenarios.road_geometry import ResetRejected
    a=route(np.array([[0.,3.],[10.,3.]]),np.array([[0.,1.],[10.,1.]]),1)
    b=route(np.array([[0.,-1.],[10.,-1.]]),np.array([[0.,-3.],[10.,-3.]]),2)
    with pytest.raises(ResetRejected,match='DISCONNECTED'):
        LaneChangeCorridor(a,b,[np.array([[0.,0.],[10.,0.]])])






def test_unqualified_trial_cannot_start_training(monkeypatch,tmp_path):
    from autonav.training.sac import five_behavior_runner as runner
    monkeypatch.setattr(runner,'prepare',lambda *a:({'training_permitted':False},None,None,None))
    with pytest.raises(ValueError,match='training is disabled'):
        runner.train(None,None,tmp_path/'never-created')
    assert not (tmp_path/'never-created').exists()
