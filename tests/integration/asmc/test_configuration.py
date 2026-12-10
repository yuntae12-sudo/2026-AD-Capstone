from types import SimpleNamespace
import numpy as np
from autonav.integration.asmc.configuration import connected_reference


def test_measured_tail_is_kept_without_choosing_a_fork():
    route=SimpleNamespace(lane_ids=['1'],center=np.array([[0.,0.],[1.,0.]]))
    graph={'1':dict(centerline=[[0,0,0],[1,0,0],[2,0,0]],successors=['2','3'])}
    points,ids,reason=connected_reference(route,graph)
    np.testing.assert_array_equal(points,[[0,0],[1,0],[2,0]])
    np.testing.assert_array_equal(route.center,[[0,0],[1,0]])
    assert ids==['1'] and reason=='FORK'


def test_unique_successor_requires_exact_observed_endpoint():
    route=SimpleNamespace(lane_ids=['1'],center=np.array([[0.,0.],[1.,0.]]))
    graph={'1':dict(centerline=[[0,0],[1,0]],successors=['2']),
           '2':dict(centerline=[[2,0],[3,0]],successors=[])}
    points,ids,reason=connected_reference(route,graph)
    assert len(points)==2 and ids==['1'] and reason=='UNRESOLVED_ENDPOINT_GAP'
    graph['2']['centerline'][0]=[1,0]
    points,ids,reason=connected_reference(route,graph)
    np.testing.assert_array_equal(points,[[0,0],[1,0],[3,0]])
    assert ids==['1','2'] and reason=='NO_SUCCESSOR'
