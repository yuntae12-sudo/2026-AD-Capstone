"""Restore ordinary longitudinal candidate authority with lateral constraints."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference import pd_profile
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v36 import TrafficAwareAvoidReference, target_lane_progress_limit


class AvoidBrakingReference(TrafficAwareAvoidReference):
    proposal_version='pd-avoid-braking-experimental-v37'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.AVOID:
            limit=target_lane_progress_limit(e,remaining)
            self.avoid_progress_limit=limit
            # The earlier 4m/s^3 cap compensated for unconstrained XY curvature;
            # it also prevented feasible braking. Lateral interpolation now has
            # its own constraints. The original 20m/s^3 hard check is unchanged.
            if limit<remaining:
                return pd_bounded_profile(speed,acceleration,desired,next_speed,limit,e.memory,16.,
                    longitudinal_kp=e.longitudinal_kp)
            return pd_profile(speed,acceleration,desired,next_speed,remaining,jerk_budget=16.)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver==Maneuver.AVOID:
            detail['generator_jerk_budget_mps3']=16.
        return proposal,dict(detail,action_semantics='pd_avoid_braking_experimental_v37')
