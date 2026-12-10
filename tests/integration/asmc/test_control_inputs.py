"""Native input cases reproduced by the full WOMD development run."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autonav.contracts.control import Ego, PDMemory
from autonav.contracts.planning import Maneuver, Source
from autonav.control.pd import emergency, pd_control
from autonav.integration.asmc.reference import ASMCReference, track_asmc_reference
from autonav.integration.asmc.traffic_input import NativeTrafficContext


def ego(speed):
    return Ego(np.zeros(2), np.array([speed, 0.]), np.zeros(2), True, 0., 4., 2.)


def test_republished_native_stop_preserves_single_sample_and_uses_common_hold():
    # A stop may carry nonzero curvature/acceleration and older geometry time.
    points = np.array([[0., 0., 0., .1, 0., -1.]])
    reference = ASMCReference(points, .1, 1.5, 'BOX_CENTER')
    memory = PDMemory(last_kappa=.05)
    control, updated = track_asmc_reference(reference, ego(.1), memory, 83, longitudinal_kp=10.)
    expected, expected_memory = emergency(ego(.1), memory, 83)
    assert reference.points.shape == (1, 6)
    np.testing.assert_array_equal(reference.points, points)
    assert not reference.points.flags.writeable
    assert control.source == Source.HOLD and control.limit_override_reason is None
    assert control.acceleration_mps2 == expected.acceleration_mps2
    assert control.curvature_per_m == expected.curvature_per_m
    assert updated == expected_memory


def test_stop_while_moving_brakes_without_claiming_hold():
    reference = ASMCReference([[0., 0., 0., 0., 0., 0.]], .1, 0., 'BOX_CENTER')
    actual = track_asmc_reference(reference, ego(5.), PDMemory(), 10, longitudinal_kp=10.)
    assert actual == emergency(ego(5.), PDMemory(), 10)


def test_negative_roundoff_velocity_is_rejected_without_clipping_input():
    points = np.array([[0., 0., 0., 0., 1., 0.], [1., 0., 0., 0., -2.842170943040401e-14, 0.]])
    original = points.copy()
    with pytest.raises(ValueError, match='forward-only'):
        ASMCReference(points, .1, 0., 'BOX_CENTER')
    np.testing.assert_array_equal(points, original)


def test_future_stop_and_expired_moving_reference_remain_invalid():
    stop = ASMCReference([[0., 0., 0., 0., 0., 0.]], .1, 2., 'BOX_CENTER')
    with pytest.raises(ValueError, match='future'):
        stop.require_current(19)
    moving = ASMCReference([[0., 0., 0., 0., 1., 0.], [1., 0., 0., 0., 1., 0.]], .1, 0., 'BOX_CENTER')
    with pytest.raises(ValueError, match='exhausted'):
        moving.require_current(1)
    assert track_asmc_reference(moving, ego(1.), PDMemory(), 0, longitudinal_kp=10.) == pd_control(
        moving, ego(1.), PDMemory(), 0, Source.NEW, longitudinal_kp=10.)


@pytest.mark.parametrize('mode', [0, 1, 5, 6])
def test_nonlateral_command_keeps_whole_connected_route(monkeypatch, mode):
    import autonav.integration.asmc.traffic_input as module
    route = object()
    context = NativeTrafficContext(route, '346')
    observed = []
    monkeypatch.setattr(module, 'mapped_route', lambda *a, **kw: pytest.fail('nonlateral route rebuilt'))
    monkeypatch.setattr(module, 'maybe_attach', lambda e, **kw: observed.append(kw))
    context.update(NS(traffic_experiment={}), dict(command_id=2, maneuver=mode, source_link='358', target_link=''),
                   dict(command_accepted=True))
    assert context.route is route and context.lane_id == '346'
    assert observed[0]['command_route'] is route


def test_merge_uses_approached_lane_instead_of_joint_link(monkeypatch):
    import autonav.integration.asmc.traffic_input as module
    context = NativeTrafficContext(NS(boundary_ids=()), '277', merge_zones=[dict(source_link='277', target_lanes=['lane:278'])])
    selected = []
    route = NS(boundary_ids=())
    corridor = object()
    monkeypatch.setattr(module, 'LaneChangeCorridor', lambda *a: corridor)
    monkeypatch.setattr(module, 'mapped_route', lambda *a, **kw: selected.append(kw) or route)
    monkeypatch.setattr(module, 'maybe_attach', lambda *a, **kw: None)
    environment = NS(traffic_experiment={}, _scenario=NS(map_features=[]), ego=None, frame=0, mission_goal=None, settings={})
    context.update(environment,
                   dict(command_id=2, maneuver=2, source_link='277', target_link='284'),
                   dict(command_accepted=True,execution_state=5))
    assert selected[0]['start_lane_id'] == 278
    assert context.route is route and context.mode == Maneuver.MERGE
    assert environment.route is corridor
    # Selecting a rear actor does not stop updating the route lifecycle.
    environment.traffic_experiment={'selected_actor_id': 11}
    context.update(environment, None, dict(execution_state=6))
    assert environment.route is route and context.corridor is None


@pytest.mark.parametrize('state', [1, 2, 3])
def test_accepted_merge_preparation_keeps_source_corridor_and_rear(monkeypatch,state):
    import autonav.integration.asmc.traffic_input as module
    source=object();observed=[]
    context=NativeTrafficContext(source,'182',merge_zones=[
        dict(source_link='182',target_lanes=['lane:177','lane:175'])])
    monkeypatch.setattr(module,'mapped_route',lambda *a,**kw:pytest.fail('preparation changed physical corridor'))
    monkeypatch.setattr(module,'maybe_attach',lambda e,**kw:observed.append(kw))
    environment=NS()
    context.update(environment,dict(command_id=1,maneuver=2,source_link=182,target_link=175),
                   dict(command_accepted=True,execution_state=state,plan_valid=False))
    assert environment.route is source and context.corridor is None
    assert observed==[dict(command_mode=Maneuver.KEEP,command_route=source)]
