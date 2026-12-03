"""Candidate speed stays steady until the commanded AVOID lane is occupied."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v33 import CorridorLateralReference
from autonav.planning.references.sac_pd_reference_v30 import RefinedCandidateReference
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times


class PDEntryReference(CorridorLateralReference):
    proposal_version = 'pd-avoid-entry-experimental-v35'

    def make_points(self,e,distances):
        points,speeds=RefinedCandidateReference.make_points(self,e,distances)
        if e.command.draft.maneuver==Maneuver.AVOID:
            shaped=pd_corridor_lateral_profile(e,distances,extra_times=low_speed_constraint_times(e.ego,distances))
            self.alignment_status='LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
            if shaped is not None:points=shaped
        return points,speeds

    def desired_speed(self, e, remaining, desired):
        value = super().desired_speed(e, remaining, desired)
        ego = e.ego
        if e.command.draft.maneuver == Maneuver.AVOID and not e.target_route.contains(
                ego.position, ego.yaw, ego.length, ego.width, .1):
            # Do not accelerate toward the obstacle while still crossing into
            # the commanded lane. A stopped ego retains a finite launch target.
            value = min(value, max(1.5, ego.speed))
        return value

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_avoid_entry_experimental_v35')
