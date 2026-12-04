"""Unadopted STOP approach profile bounded by the existing PD response."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v11 import PDMapEndRestartReference
from autonav.planning.references.longitudinal import pd_bounded_profile


class PDStopApproachReference(PDMapEndRestartReference):
    proposal_version='pd-bounded-stop-approach-experimental-v12'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP:
            return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,e.memory,budget,
                                      longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_bounded_stop_approach_experimental_v12',
                             stop_pd_distance_constraint=e.command.draft.maneuver==Maneuver.STOP)
