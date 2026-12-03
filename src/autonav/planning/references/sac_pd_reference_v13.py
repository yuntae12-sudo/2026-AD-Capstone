"""Unadopted STOP-only generator headroom inside the unchanged 20 m/s³ check."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v12 import PDStopApproachReference
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile


class StopJerkHeadroomReference(PDStopApproachReference):
    proposal_version='pd-stop-jerk-headroom-experimental-v13'
    stop_generator_jerk_budget=19.5

    def stop_profile_budget(self,e,budget):
        return self.stop_generator_jerk_budget

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP:
            return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,
                                      e.memory,self.stop_profile_budget(e,budget),
                                      longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver==Maneuver.STOP and 'known_distance_m' in detail:
            detail=dict(detail,generator_jerk_budget_mps3=self.stop_profile_budget(e,detail['generator_jerk_budget_mps3']))
        return proposal,dict(detail,action_semantics='pd_stop_jerk_headroom_experimental_v13')
