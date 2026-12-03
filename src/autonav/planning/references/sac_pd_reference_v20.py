"""Traffic STOP uses its existing goal band when a braking rear car closes in."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference_v19 import CurvedLaunchReference
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile


class TrafficStopReference(CurvedLaunchReference):
    proposal_version='pd-traffic-stop-band-experimental-v20'
    traffic_goal_offset_m=.5

    def rear_braking_traffic_stop(self,e):
        if (e.command.draft.maneuver!=Maneuver.STOP or e.stop_reasons!={'traffic'}
                or e._map_stops()):
            return False
        forward=np.array([np.cos(e.ego.yaw),np.sin(e.ego.yaw)])
        return any(o.prediction_deceleration_mps2>.1
                   and -30.<float((o.position-e.ego.position)@forward)<0.
                   for o in e._check_objects())

    def desired_speed(self,e,remaining,desired):
        if not self.rear_braking_traffic_stop(e):
            return super().desired_speed(e,remaining,desired)
        distance=(project(e.route.center,e.command.draft.target_pose_world[:2])[0]
                  -project(e.route.center,e.ego.position)[0]+self.traffic_goal_offset_m)
        braking=min(2.,e.ego.speed**2/(2*max(distance,.05)))
        return max(0.,e.ego.speed-braking/.8)

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if self.rear_braking_traffic_stop(e):
            # Nominal target remains fixed. Use part of the existing 1m band;
            # no map STOP or hard completion/overshoot boundary is changed.
            return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining+.3+self.traffic_goal_offset_m,
                e.memory,budget,longitudinal_kp=e.longitudinal_kp)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_traffic_stop_band_experimental_v20',
                             traffic_goal_offset_m=self.traffic_goal_offset_m,
                             rear_braking_traffic_stop=self.rear_braking_traffic_stop(e))
