"""Keep the approach aligned before a STOP, rather than repair its final pose."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v23 import TrafficStopClearanceReference
from autonav.planning.references.sac_lateral_profile import bounded_lateral_profile


class AlignedStopReference(TrafficStopClearanceReference):
    proposal_version='pd-aligned-stop-experimental-v24'

    def align_profile(self,e,distances):
        return bounded_lateral_profile(e,distances)

    def make_points(self,e,distances):
        points,speeds=super().make_points(e,distances)
        self.alignment_status='NOT_REQUIRED'
        if e.command.draft.maneuver==Maneuver.STOP and e.ego.speed<2.:
            shaped=self.align_profile(e,distances)
            self.alignment_status='LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
            if shaped is not None:points=shaped
        return points,speeds

    def center(self,e,token,original):
        self.alignment_status='NOT_GENERATED'
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_aligned_stop_experimental_v24',
                             approach_alignment=self.alignment_status)
