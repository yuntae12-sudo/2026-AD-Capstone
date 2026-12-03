from dataclasses import replace
import numpy as np
import pytest
from autonav.environment.five_behavior.geometry import choose_avoid, surrounding_sectors, LaneChangeCorridor
from autonav.environment.womd_control.control import Ego
from autonav.environment.womd_control.geometry import Route
from autonav.environment.womd_control.geometry import ResetRejected
from autonav.contracts.planning import Maneuver
from autonav.contracts.observation import CoreObservation
from autonav.training.sac.five_behavior import BalancedBehaviorReplay
from autonav.training.sac.replay import Transition


def test_avoid_priority_cannot_trade_safety_for_speed():
    left=dict(lane_id=2,direction='LEFT',safety=5.,progress=3.)
    right=dict(lane_id=3,direction='RIGHT',safety=4.,progress=15.)
    assert choose_avoid([left,right],.05,.1)==left
    right['safety']=5.;assert choose_avoid([left,right],.05,.1)==right
    left['progress']=15.;assert choose_avoid([right,left],.05,.1)==left
    assert choose_avoid([], .05,.1) is None


def test_eight_sectors_retain_multiple_objects():
    e=Ego(np.zeros(2),np.zeros(2),np.zeros(2),True,0.,4.,2.)
    objs={i:replace(e,position=10*np.array([np.cos(i*np.pi/4),np.sin(i*np.pi/4)])) for i in range(8)}
    objs[8]=replace(e,position=np.array([20.,0.]))
    sectors=surrounding_sectors(e,objs)
    assert all(sectors.values()) and sorted(sectors['front'])==[0,8]


def test_corridor_is_connected_map_union_not_a_hull_across_missing_road():
    def lane(y,lid):
        center=np.array([[0.,y],[30.,y]])
        left=center+[0.,2.];right=center-[0.,2.]
        return Route(str(lid),(lid,),center,left,right,np.r_[left,right[::-1]],
                     np.array([10.,10.]),2.,20.,(lid+10,lid+20))
    corridor=LaneChangeCorridor(lane(0.,1),lane(4.,2))
    assert corridor.contains(np.array([10.,2.]),0.,4.,2.)
    assert not corridor.contains(np.array([10.,7.]),0.,4.,2.)
    with pytest.raises(ResetRejected,match='DISCONNECTED'):
        LaneChangeCorridor(lane(0.,1),lane(10.,3))


def observation(mode):
    o=CoreObservation.empty();f={k:v.copy() for k,v in o.features.items()}
    m={k:v.copy() for k,v in o.field_masks.items()}
    f['command'][list(Maneuver).index(mode)]=1;m['command'][:5]=True
    return CoreObservation(f,m,o.item_masks)


def test_balanced_replay_refuses_missing_modes_and_preserves_actions(tmp_path):
    r=BalancedBehaviorReplay(30,versions={'five':'v1'})
    with pytest.raises(ValueError,match='missing'):r.sample(10)
    for mode in Maneuver:
        o=observation(mode)
        for _ in range(1 if mode!=Maneuver.KEEP else 10):
            r.add(Transition(o,np.zeros((30,2),np.float64),-1.,o,3,True,True,False,'uid','scene',0))
    b=r.sample(25)
    assert np.all(np.sum(b['observation']['features']['command'][:,:5],axis=0)==5)
    np.testing.assert_allclose(b['discount'],.99**3)
    path=tmp_path/'replay.npz';r.save(path)
    restored=BalancedBehaviorReplay.load(path,{'five':'v1'})
    assert all(len(ids) for ids in restored.mode_indices.values())
    np.testing.assert_array_equal(r.sample(25)['raw_u'],restored.sample(25)['raw_u'])
