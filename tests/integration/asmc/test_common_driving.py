from types import SimpleNamespace as NS
import numpy as np
from autonav.contracts.control import Ego
from autonav.scenarios.road_geometry import Route
from autonav.evaluation.common_driving import CommonDrivingTask


def environment():
    center=np.array([[0.,0.],[100.,0.]])
    route=Route('fixture',(1,),center,center+[0,3],center-[0,3],
        np.array([[0,3],[100,3],[100,-3],[0,-3]],float),np.array([15.,15.]),5.,80.,())
    ego=Ego(np.array([10.,0.]),np.array([1.,0.]),np.zeros(2),True,0.,4.,2.)
    return NS(route=route,ego=ego,mission_goal=np.array([80.,0.]),frame=2,last_frame=200,
        tick=0,longitudinal_kp=10.,settings={},waymax_offroad=False,metrics_valid=True,_objects=lambda:{})


def test_common_goal_and_policy_command_scope_are_independent():
    from dataclasses import replace
    e=environment();task=CommonDrivingTask(e)
    e.ego=replace(e.ego,position=np.array([81.,0.]))
    a=task.measure(e,mode='KEEP');b=task.measure(e,mode='AVOID')
    assert a['terminal']==b['terminal']=='ROUTE_GOAL'
    assert a['supported_command'] and not b['supported_command']


def test_collision_precedes_goal_and_route_change_is_not_hidden():
    from dataclasses import replace
    e=environment();task=CommonDrivingTask(e)
    e.ego=replace(e.ego,position=np.array([81.,0.]));e._objects=lambda:{7:e.ego}
    e.route=replace(e.route,goal_s=85.)
    result=task.measure(e,mode='FOLLOW')
    assert result['terminal']=='COLLISION' and result['collision_actor_ids']==[7]
    assert not result['route_unchanged']
