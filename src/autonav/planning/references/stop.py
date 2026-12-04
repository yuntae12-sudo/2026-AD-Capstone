"""Canonical stop calculations; preserve controller and checker semantics."""

import numpy as np
from autonav.contracts.planning import Source
from autonav.planning.trajectory import Trajectory
from autonav.safety.trajectory import SceneObjects
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import box, project

def rear_clearance_positions(ego,objects):
    forward=(ego.velocity/ego.speed if ego.speed>=.01
             else np.array([np.cos(ego.yaw),np.sin(ego.yaw)]))
    normal=np.array([-forward[1],forward[0]])
    lower=np.zeros(30)
    for other in objects:
        if float((other.position-ego.position)@forward)>=0:continue
        predicted=SceneObjects([other])
        corners=box(np.zeros(2),other.yaw,other.length,other.width)
        along_max=np.max(corners@forward);side=corners@normal
        for i,t in enumerate(np.arange(1,31)*.1):
            delta=predicted.positions_at(t)[0]-ego.position;lateral=float(delta@normal)
            if lateral+side.min()>ego.width/2+.3 or lateral+side.max()<-ego.width/2-.3:continue
            lower[i]=max(lower[i],float(delta@forward)+along_max+ego.length/2+.3+.005)
    return lower


def traffic_stop_distance(e,offset):
    return max(0.,project(e.route.center,e.command.draft.target_pose_world[:2])[0]
               -project(e.route.center,e.ego.position)[0]+offset)


def reference_stop_excess(e,proposal):
    """Use the command checker's reference footprint, times and heading.

    PD lag can keep the virtual car inside while the proposed reference has
    already crossed the STOP boundary. Refining only the virtual trajectory
    therefore misses a command violation even for a zero-residual reference.
    """
    tr=Trajectory(proposal)
    limit=(project(e.route.center,e.command.draft.target_pose_world[:2])[0]
           +e.ego.length/2+e.settings['stop_position_tolerance_m'])
    times=np.arange(e.tick*.1,tr.end+1e-8,.02)
    corners=np.array([box(p,y,e.ego.length,e.ego.width)
                      for p,y in zip(tr.evaluate(times),tr.yaws(times))])
    front=e.route.project_many(corners.reshape(-1,2))[0]
    return max(0.,float(np.max(front)-limit))


def virtual_stop_excess(e,proposal):
    tr=Trajectory(proposal);ego=e.ego;memory=e.memory
    limit=(project(e.route.center,e.command.draft.target_pose_world[:2])[0]
           +ego.length/2+e.settings['stop_position_tolerance_m'])
    excess=0.
    for tick in range(e.tick,int(round(tr.end/.1))):
        control,memory=pd_control(tr,ego,memory,tick,Source.NEW,longitudinal_kp=e.longitudinal_kp)
        for dt in np.arange(.02,.10001,.02):
            pose=advance(ego,control.acceleration_mps2,control.curvature_per_m,float(dt))
            front=max(e.route.project_many(box(pose.position,pose.yaw,pose.length,pose.width))[0])
            excess=max(excess,float(front-limit))
        ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
    return excess
