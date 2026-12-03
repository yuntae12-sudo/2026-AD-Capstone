"""Preserve signed distance to the traffic STOP boundary after passing its center."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v27 import RearConstrainedStopReference, rear_clearance_positions


def traffic_stop_distance(e,offset):
    return max(0.,project(e.route.center,e.command.draft.target_pose_world[:2])[0]
               -project(e.route.center,e.ego.position)[0]+offset)


class SignedTrafficStopReference(RearConstrainedStopReference):
    proposal_version='pd-signed-traffic-stop-experimental-v28'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP and e.stop_reasons=={'traffic'} and not e._map_stops():
            lower=rear_clearance_positions(e.ego,e._check_objects())
            active=bool(np.any(lower>0))
            offset=e.settings['stop_position_tolerance_m']-.01 if active else self.traffic_goal_offset_m
            # `remaining` was clipped at zero upstream. Adding a reserve back
            # to it grants fresh travel after the nominal goal has been passed.
            distance=traffic_stop_distance(e,offset)
            self.rear_constraint=dict(active=active,minimum_horizon_progress_m=float(lower[-1]),
                                      maximum_goal_progress_m=float(distance),signed_goal_distance=True)
            points=pd_bounded_profile(speed,acceleration,desired,next_speed,distance,e.memory,budget,
                longitudinal_kp=e.longitudinal_kp,minimum_positions=lower if active else None)
            self.rear_constraint['feasible']=points is not None
            return points
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_signed_traffic_stop_experimental_v28')
