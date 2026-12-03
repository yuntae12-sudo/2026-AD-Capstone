"""Comparison-only rear clearance constraints inside the traffic STOP goal band."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import SceneObjects
from autonav.environment.womd_control.geometry import box, project
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v26 import ApproachingRearStopReference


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


class RearConstrainedStopReference(ApproachingRearStopReference):
    proposal_version='pd-rear-constrained-stop-experimental-v27'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP and e.stop_reasons=={'traffic'} and not e._map_stops():
            lower=rear_clearance_positions(e.ego,e._check_objects())
            if np.any(lower>0):
                # Leave 1 cm inside the existing 1 m completion/overshoot band.
                # This is a generator constraint, never a relaxed safety margin.
                distance=max(0.,project(e.route.center,e.command.draft.target_pose_world[:2])[0]
                    -project(e.route.center,e.ego.position)[0]+e.settings['stop_position_tolerance_m']-.01)
                self.rear_constraint=dict(active=True,minimum_horizon_progress_m=float(lower[-1]),
                                          maximum_goal_progress_m=float(distance))
                points=pd_bounded_profile(speed,acceleration,desired,next_speed,distance,e.memory,budget,
                    longitudinal_kp=e.longitudinal_kp,minimum_positions=lower)
                self.rear_constraint['feasible']=points is not None
                return points
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        self.rear_constraint=dict(active=False)
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_rear_constrained_stop_experimental_v27',
                             rear_position_constraint=self.rear_constraint)
