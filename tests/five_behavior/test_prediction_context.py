from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
from scripts.sac_drive_context import checker_prediction_snapshot, plain
from autonav.environment.womd_control.control import Ego


def test_context_distinguishes_raw_actor_from_actual_checker_braking_forecast():
    raw=Ego(np.array([-20.,0.]),np.array([6.,0.]),np.zeros(2),False,0.,4.,2.)
    predicted=replace(raw,prediction_deceleration_mps2=2.)
    env=NS(settings={'experimental_prediction':{'model':'trial'}},_check_objects=lambda:[predicted])
    snapshot=plain(checker_prediction_snapshot(env,{370:raw}))
    assert raw.prediction_deceleration_mps2==0.
    actor=snapshot['actors'][0]
    assert snapshot['model']=='trial' and actor['observed_id']==370
    assert actor['prediction_deceleration_mps2']==2.
    np.testing.assert_allclose(actor['predicted_xy'],[[-15.,0.],[-12.,0.],[-11.,0.]])


def test_ambiguous_and_cached_actor_identity_is_not_guessed():
    raw=Ego(np.zeros(2),np.array([6.,0.]),np.zeros(2),False,0.,4.,2.)
    cached=replace(raw,position=np.array([10.,0.]))
    env=NS(settings={},_check_objects=lambda:[raw,cached])
    actors=checker_prediction_snapshot(env,{1:raw,2:raw})['actors']
    assert actors[0]['observed_id'] is None and actors[0]['observed_id_candidates']==[1,2]
    assert actors[1]['observed_id'] is None and actors[1]['observed_id_candidates']==[]
