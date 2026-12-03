"""Recorded near-boundary failure: current LP feasible, next LP infeasible."""
import json
from pathlib import Path
import numpy as np
import pytest
from autonav.environment.womd_control.control import PDMemory
from autonav.environment.womd_control.interpolation import FIVE_POINT, interpolation_scope
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_viability import one_step_scope, enabled


def recorded_arguments():
    c=json.loads((Path(__file__).parents[1]/'fixtures/pd_recursive_feasibility.json').read_text())
    d=c['detail'];v=np.array(c['ego']['velocity']);speed=np.linalg.norm(v)
    return dict(speed=speed,acceleration=np.array(c['ego']['acceleration'])@v/speed,
        desired=d['desired_speed_mps'],first_reference=d['requested_first_reference_speed_mps'],
        distance=d['known_distance_m'],memory=PDMemory(**c['memory']),
        budget=d['generator_jerk_budget_mps3'],longitudinal_kp=10.,
        minimum_positions=np.zeros(30),maximum_positions=np.full(30,d['known_distance_m']))


def test_recorded_feasible_candidate_is_replaced_only_when_next_model_fails():
    arguments=recorded_arguments()
    with interpolation_scope(FIVE_POINT):
        baseline=pd_bounded_profile(**arguments)
        assert baseline is not None
        with one_step_scope() as history:
            shaped=pd_bounded_profile(**arguments)
        assert len(history)==1
        assert history[0]['status']=='BRAKING_RESTORES_NEXT_MODEL'
        assert history[0]['before']['next_acceleration_mps2']==pytest.approx(-2.450779,abs=1e-5)
        assert history[0]['after']['next_acceleration_mps2']==pytest.approx(-2.839835,abs=1e-5)
        assert not np.allclose(shaped,baseline)
        # The ordinary solve remains reproducible outside the opt-in scope.
        np.testing.assert_array_equal(pd_bounded_profile(**arguments),baseline)
    assert not enabled()


def test_moving_envelopes_are_not_silently_extrapolated():
    arguments=recorded_arguments()
    arguments['maximum_positions']=np.linspace(arguments['distance'],arguments['distance']+.1,30)
    with interpolation_scope(FIVE_POINT):
        baseline=pd_bounded_profile(**arguments)
        with one_step_scope() as history:
            shaped=pd_bounded_profile(**arguments)
        assert history==[dict(status='MOVING_ENVELOPE_NOT_SUPPORTED')]
        np.testing.assert_array_equal(shaped,baseline)


def test_scope_restores_after_failed_solve():
    with pytest.raises(RuntimeError):
        with one_step_scope():
            assert enabled()
            raise RuntimeError('diagnostic failure')
    assert not enabled()


@pytest.mark.parametrize('name',['predictive_stop_geometry','one_step_feasibility'])
def test_new_comparison_configuration_loads_without_enabling_training(name):
    from autonav.training.sac.five_behavior_data import load_configuration
    config=load_configuration(Path(__file__).parents[2]/f'configs/experiments/sac_five_behavior_{name}_trial.json')
    assert config['training_permitted'] is False
