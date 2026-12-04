"""Traffic STOP uses a stable goal band and feasible rear-clearance speed range."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.longitudinal import pd_bounded_profile
from autonav.planning.references.stop import rear_clearance_positions
from autonav.planning.references.sac_pd_reference_v28 import SignedTrafficStopReference
from autonav.planning.references.stop import traffic_stop_distance


class StableRearStopReference(SignedTrafficStopReference):
    proposal_version='pd-stable-rear-stop-experimental-v29'

    def goal_distance(self,e):
        return traffic_stop_distance(e,e.settings['stop_position_tolerance_m']-.01)

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP and e.stop_reasons=={'traffic'} and not e._map_stops():
            lower=rear_clearance_positions(e.ego,e._check_objects());active=bool(np.any(lower>0))
            distance=self.goal_distance(e)
            ceiling=min(15.,e.route.speed_limit(e.ego.position))
            self.rear_constraint=dict(active=active,minimum_horizon_progress_m=float(lower[-1]),
                maximum_goal_progress_m=float(distance),signed_goal_distance=True,stable_goal_band=True,
                velocity_ceiling_mps=float(ceiling) if active else None)
            points=pd_bounded_profile(speed,acceleration,desired,next_speed,distance,e.memory,budget,
                longitudinal_kp=e.longitudinal_kp,minimum_positions=lower if active else None,
                velocity_ceiling=ceiling if active else None)
            self.rear_constraint['feasible']=points is not None
            return points
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_stable_rear_stop_experimental_v29')
