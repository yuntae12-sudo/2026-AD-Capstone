"""Time-indexed progress constraints for the unchanged scene predictor.

These are conservative candidate constraints, not collision certificates.
They retain current front/rear ordering instead of treating a rear vehicle's
future crossing of the ego's *current* position as a stationary front wall.
"""
from dataclasses import dataclass
import numpy as np
from autonav.environment.womd_control.control import SceneObjects
from autonav.environment.womd_control.geometry import project
from autonav.planning.traffic_projection import traffic_station


@dataclass(frozen=True)
class ProgressEnvelope:
    minimum: np.ndarray
    maximum: np.ndarray
    front_count: int
    rear_count: int


def target_lane_progress_envelope(e, remaining):
    ego=e.ego;route=e.target_route
    start=project(route.center,ego.position)[0]
    objects=e._check_objects();scene=SceneObjects(objects)
    ahead=[traffic_station(route.center,o.position)[0]>=start for o in objects]
    lower=np.zeros(30);upper=np.full(30,float(remaining))
    front=set();rear=set()
    for i,t in enumerate(np.arange(1,31)*.1):
        for index,(actor,point) in enumerate(zip(objects,scene.positions_at(float(t)))):
            s,nearest,tangent=traffic_station(route.center,point)
            normal=np.array([-tangent[1],tangent[0]])
            delta=actor.yaw-np.arctan2(tangent[1],tangent[0])
            half_l=(actor.length*abs(np.cos(delta))+actor.width*abs(np.sin(delta)))/2
            half_w=(actor.width*abs(np.cos(delta))+actor.length*abs(np.sin(delta)))/2
            if abs((point-nearest)@normal)>=half_w+ego.width/2+.35:
                continue
            clearance=half_l+ego.length/2+.35
            if ahead[index]:
                upper[i]=min(upper[i],s-start-clearance);front.add(index)
            else:
                lower[i]=max(lower[i],s-start+clearance);rear.add(index)
    return ProgressEnvelope(lower,upper,len(front),len(rear))
