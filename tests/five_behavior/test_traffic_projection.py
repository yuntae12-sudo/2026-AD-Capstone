from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from autonav.environment.womd_control.control import Ego
from autonav.planning.traffic_projection import traffic_station


def test_traffic_can_pass_either_endpoint_without_inventing_ego_road():
    line=np.array([[0.,0.],[100.,0.]])
    assert traffic_station(line,np.array([120.,1.]))[0]==120.
    assert traffic_station(line,np.array([-20.,1.]))[0]==-20.
    assert traffic_station(line,np.array([50.,1.]))[0]==50.
    np.testing.assert_array_equal(line,[[0,0],[100,0]])


def test_front_past_map_end_is_not_a_stationary_obstacle_at_endpoint():
    from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope
    ego=Ego(np.array([80.,0.]),np.array([10.,0.]),np.zeros(2),True,0.,4.,2.)
    front=replace(ego,position=np.array([120.,0.]))
    env=NS(ego=ego,target_route=NS(center=np.array([[0.,0.],[100.,0.]])),_check_objects=lambda:[front])
    envelope=target_lane_progress_envelope(env,17.)
    np.testing.assert_allclose(envelope.maximum,17.)  # ego finite-map ceiling retained
    env.ego=replace(ego,position=np.zeros(2));env._check_objects=lambda:[replace(front,position=np.array([-10.,0.]))]
    envelope=target_lane_progress_envelope(env,30.)
    assert envelope.rear_count==1 and envelope.front_count==0
    assert envelope.minimum[-1]==pytest.approx(24.35)
