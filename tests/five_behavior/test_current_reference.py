"""The current selector must preserve the pre-consolidation command behavior.

The historical class is an explicit comparison oracle, not the current path.
When retiring historical runtime options, retain equivalent frozen fixtures.
"""
from autonav.planning.references import command_reference
from autonav.planning.references.sac_keep_forecast_reference import KeepForecastReference
from tests.reference_edge_cases import capture
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.control import Ego, PDMemory
from autonav.contracts.planning import Maneuver, ObservationToken
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.planning.fan.configuration import command_selector
from autonav.planning.interpolation import interpolation_scope
from autonav.planning.sac.policy import proposal_from_action
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import check_trajectory
from autonav.scenarios.road_geometry import Route
from tests.reference_baseline import plain


def test_current_reference_preserves_boundaries_and_state_transitions(monkeypatch):
    current = capture()
    monkeypatch.setattr(command_reference, 'CommandReference', KeepForecastReference)
    historical = capture()
    assert current == historical


@pytest.mark.parametrize('raw_scale', [0., .001])
def test_recorded_finite_map_restart_preserves_candidates_and_pd_checks(monkeypatch, raw_scale):
    data = json.loads((Path(__file__).parents[1]/'fixtures/finite_map_launch_stop58740.json').read_text())
    ego = Ego(**{k: np.array(v) if isinstance(v, list) else v for k, v in data['ego'].items()})
    route = Route(**{k: np.array(v) if k in ('center', 'left', 'right', 'polygon', 'speeds')
                    else tuple(v) if isinstance(v, list) else v for k, v in data['route'].items()})
    memory = PDMemory(**data['memory'])
    token = ObservationToken('recorded-restart', 'stop58740', 180, 0)
    e = NS(ego=ego, route=route, target_route=route, memory=memory, tick=180, token=token,
           episode_uid=token.episode_uid, longitudinal_kp=10.,
           interpolation_method='local_five_point_v1',
           command=NS(command_id=1, draft=NS(maneuver=Maneuver.KEEP, desired_speed_mps=10.)),
           planning_anchor=lambda _: ego, _check_objects=lambda: [], _trajectory=Trajectory)
    e.proposal_from_world = lambda *args, **kw: SACPlanningEnvironment.proposal_from_world(e, *args, **kw)
    e._check = lambda tr, objects: check_trajectory(tr, ego, route, objects, memory, 180, longitudinal_kp=10.)
    settings = json.loads(Path('configs/experiments/sac_fan_keep_avoid_safety_compare_20261202.json').read_text())
    original = proposal_from_action(e, token, np.random.default_rng(0).normal(0., raw_scale, (30, 2)))
    results = []
    for factory in (command_reference.CommandReference, KeepForecastReference):
        with monkeypatch.context() as m:
            m.setattr(command_reference, 'CommandReference', factory)
            selector = command_selector(settings)
            root = selector.restart
            while hasattr(root, 'reference'):
                root = root.reference
            assert root.near_end_restart(e)
            with interpolation_scope(e.interpolation_method):
                proposal, detail = selector.select(e, token, original)
            results.append(plain(dict(proposal=proposal, detail=detail), token.episode_uid))
    assert results[0] == results[1]


def test_new_stop_goal_releases_previous_settling_state():
    route = NS(center=np.array([[-20., 0.], [100., 0.]]), goal_s=115.,
               speed_limit=lambda _: 15.)
    e = NS(ego=Ego(np.zeros(2), np.zeros(2), np.zeros(2), True, 0., 4., 2.),
           route=route, episode_uid='settling-fixture',
           command=NS(command_id=1, draft=NS(maneuver=Maneuver.STOP, target_pose_world=np.zeros(3))),
           stop_reasons={'traffic'}, _map_stops=lambda: [], _check_objects=lambda: [],
           settings=dict(stop_position_tolerance_m=1., stop_speed_tolerance_mps=.2,
                         stop_comfort_decel_mps2=2.))
    references = [command_reference.CommandReference(None), KeepForecastReference(None)]
    for reference in references:
        assert reference.desired_speed(e, 0., 0.) == 0.
        assert reference.settling_stop_key == ('settling-fixture', 1)
    e.command.command_id = 2
    e.command.draft.target_pose_world = np.array([10., 0., 0.])
    outputs = [reference.desired_speed(e, 9.7, 10.) for reference in references]
    assert outputs[0] == outputs[1] and outputs[0] > 0.
    assert all(reference.settling_stop_key is None for reference in references)
