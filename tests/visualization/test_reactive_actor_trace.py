import pytest
from autonav.visualization.five_behavior_trace import reactive_actor_overlay


def test_reactive_poses_replace_log_once_active_and_disappearance_is_not_hidden():
    actors=[dict(id=7,xy=[99,99]),dict(id=8,xy=[3,4])]
    traffic=dict(selected_actor_id=7,activation_tick=2)
    pose=dict(selected_actor_id=7,valid=True,position=[1,2],yaw=0.,length=4.,width=2.,speed_mps=3.)
    assert reactive_actor_overlay(actors,traffic,{},2)==actors
    actual=reactive_actor_overlay(actors,traffic,{3:pose},3)
    assert next(a for a in actual if a['id']==7)['xy']==[1,2]
    assert next(a for a in actual if a['id']==8)==actors[1]
    assert reactive_actor_overlay(actors,traffic,{3:dict(pose,valid=False)},3)==[actors[1]]


def test_missing_actual_geometry_never_falls_back_to_logged_future():
    traffic=dict(selected_actor_id=7,activation_tick=0)
    with pytest.raises(ValueError,match='missing actual'):reactive_actor_overlay([],traffic,{},1)
    with pytest.raises(ValueError,match='cannot fabricate'):
        reactive_actor_overlay([],traffic,{1:dict(selected_actor_id=7,valid=True,position=[1,2])},1)
