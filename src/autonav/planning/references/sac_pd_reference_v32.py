"""Experimental lateral interpolation constraints during every replanning tick."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v30 import RefinedCandidateReference
from autonav.planning.references.sac_maneuver_lateral import maneuver_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times


class ManeuverLateralReference(RefinedCandidateReference):
    proposal_version = 'pd-replanned-lateral-experimental-v32'

    def make_points(self, e, distances):
        points, speeds = super().make_points(e, distances)
        if e.command.draft.maneuver in (Maneuver.MERGE, Maneuver.AVOID):
            shaped = maneuver_lateral_profile(e, distances, extra_times=low_speed_constraint_times(e.ego, distances))
            self.alignment_status = ('LP_INFEASIBLE' if shaped is None
                                     else 'SHAPED_FULL_CHECK_REQUIRED')
            if shaped is not None:
                points = shaped
        return points, speeds

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_replanned_lateral_experimental_v32')
