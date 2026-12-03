"""Recorded low-speed failures must use a genuinely affine solver model."""
import json
from pathlib import Path

import numpy as np
import pytest

from autonav.contracts.planning import ContractError
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.environment.womd_control.interpolation import FIVE_POINT, interpolation_scope
from autonav.planning.references.sac_lateral_profile import _trajectory, _lateral_matrices
from autonav.planning.references.sac_linear_model import linear_candidate_scope, raw_candidate_model, candidate_stationary_suffix

CASES = json.loads((Path(__file__).parents[1] / 'fixtures/lateral_alignment_affine.json').read_text())


@pytest.mark.parametrize('version', ['linear', 'aligned'])
def test_trial_configuration_loads_real_selector(version):
    from autonav.training.sac.five_behavior_data import load_configuration
    configuration = Path(__file__).parents[2]/f'configs/experiments/sac_five_behavior_{version}_consistency_trial.json'
    assert load_configuration(configuration)['training_permitted'] is False


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['scene_id'])
def test_recorded_low_speed_models_are_affine_without_suffix_edits(case):
    ego = case['ego']
    velocity = np.array(ego['velocity'])
    acceleration = np.array(ego['acceleration'])
    forward = velocity / np.linalg.norm(velocity)
    normal = np.array([-forward[1], forward[0]])
    local = (np.array(case['world_xy']) - ego['position']) @ np.array([forward, normal]).T
    # Use the original solver distances to avoid world-coordinate cancellation.
    x, y = np.array(case['distances']), local[:, 1]
    v, a = [velocity @ forward, velocity @ normal], [acceleration @ forward, acceleration @ normal]
    with interpolation_scope(FIVE_POINT):
        legacy = _trajectory(x, y, v, a)
        legacy_base = _trajectory(x, np.zeros(30), v, a)
        times, matrices = _lateral_matrices()
        legacy_errors = []
        for order, matrix in zip((1, 2, 3), matrices):
            predicted = legacy_base.evaluate(times, order).copy()
            predicted[:, 1] += matrix @ y
            legacy_errors.append(np.max(abs(predicted - legacy.evaluate(times, order))))
        assert max(legacy_errors) > 1e-3  # The old decomposition is not linear.
        with linear_candidate_scope():
            full = _trajectory(x, y, v, a)
            base = _trajectory(x, np.zeros(30), v, a)
            times, matrices = _lateral_matrices()
            assert not full.edited_indices
            np.testing.assert_allclose(full.evaluate(np.arange(1,31)*.1), np.c_[x,y], atol=1e-12)
            np.testing.assert_allclose(full.evaluate(0,1), v, atol=1e-12)
            np.testing.assert_allclose(full.evaluate(0,2), a, atol=1e-12)
            for order, matrix in zip((1, 2, 3), matrices):
                predicted = base.evaluate(times, order).copy()
                predicted[:, 1] += matrix @ y
                np.testing.assert_allclose(predicted, full.evaluate(times, order), atol=1e-9)


def test_raw_model_cannot_be_executed_and_scope_restores_after_failure():
    e = SACPlanningEnvironment()
    with pytest.raises(RuntimeError):
        with linear_candidate_scope():
            tr = _trajectory(np.zeros(30), np.zeros(30), [0.,0.], [0.,0.])
            with pytest.raises(ContractError, match='CANDIDATE_LINEAR_MODEL_NOT_EXECUTABLE'):
                e._check(tr, [])
            raise RuntimeError('failed candidate')
    assert not raw_candidate_model()
    actual = _trajectory(np.zeros(30), np.zeros(30), [0.,0.], [0.,0.])
    assert actual.stationary_alignment_enabled
    assert actual.edited_indices


def test_fixed_alignment_regime_matches_execution_and_remains_affine():
    case=CASES[1];ego=case['ego'];velocity=np.array(ego['velocity'])
    acceleration=np.array(ego['acceleration']);forward=velocity/np.linalg.norm(velocity)
    normal=np.array([-forward[1],forward[0]])
    x=np.array(case['distances']);y=(np.array(case['world_xy'])-ego['position'])@normal
    v=[velocity@forward,velocity@normal];a=[acceleration@forward,acceleration@normal]
    with interpolation_scope(FIVE_POINT):
        actual=_trajectory(x,y,v,a)
        assert actual.edited_indices[0]==16
        with linear_candidate_scope():
            raw_times,raw_matrices=_lateral_matrices()
            with linear_candidate_scope((16,False)):
                fixed=_trajectory(x,y,v,a);base=_trajectory(x,np.zeros(30),v,a)
                times,matrices=_lateral_matrices()
                assert not np.allclose(matrices,raw_matrices)
                for order,matrix in zip((1,2,3),matrices):
                    predicted=base.evaluate(times,order).copy();predicted[:,1]+=matrix@y
                    np.testing.assert_allclose(predicted,fixed.evaluate(times,order),atol=1e-9)
                    np.testing.assert_allclose(fixed.evaluate(times,order),actual.evaluate(times,order),atol=1e-9)
            assert candidate_stationary_suffix() is None
            np.testing.assert_array_equal(_lateral_matrices()[1],raw_matrices)
    assert not raw_candidate_model()
