"""Comparison-only rear clearance constraints inside the traffic STOP goal band."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.safety.trajectory import SceneObjects
from autonav.scenarios.road_geometry import box, project
from autonav.planning.references.longitudinal import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v26 import ApproachingRearStopReference


from autonav.planning.references.stop import rear_clearance_positions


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
