"""AVOID candidate progress respects existing predicted target-lane traffic."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import SceneObjects
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v35 import PDEntryReference


def target_lane_progress_limit(e, remaining):
    """Conservative upper bound; current objects and existing predictor only."""
    ego=e.ego;route=e.target_route
    start=project(route.center,ego.position)[0]
    objects=e._check_objects();scene=SceneObjects(objects)
    limit=remaining
    for t in np.arange(0.,3.001,.1):
        for actor,point in zip(objects,scene.positions_at(float(t))):
            s,nearest,tangent=project(route.center,point)
            normal=np.array([-tangent[1],tangent[0]])
            delta=actor.yaw-np.arctan2(tangent[1],tangent[0])
            half_l=(actor.length*abs(np.cos(delta))+actor.width*abs(np.sin(delta)))/2
            half_w=(actor.width*abs(np.cos(delta))+actor.length*abs(np.sin(delta)))/2
            gap=s-start-half_l-ego.length/2-.35
            if s>start and abs((point-nearest)@normal)<half_w+ego.width/2+.35:
                limit=min(limit,max(0.,gap))
    return limit


class TrafficAwareAvoidReference(PDEntryReference):
    proposal_version='pd-traffic-aware-avoid-experimental-v36'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.AVOID:
            limit=target_lane_progress_limit(e,remaining)
            self.avoid_progress_limit=limit
            if limit<remaining:
                return pd_bounded_profile(speed,acceleration,desired,next_speed,limit,e.memory,4.,
                    longitudinal_kp=e.longitudinal_kp)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        self.avoid_progress_limit=None
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_traffic_aware_avoid_experimental_v36',
                            avoid_progress_limit_m=self.avoid_progress_limit)
