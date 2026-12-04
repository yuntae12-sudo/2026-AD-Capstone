"""Candidate-only reference/PD STOP bound refinement and interpolation headroom."""
import numpy as np
from autonav.contracts.planning import Maneuver, Source
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import box, project
from autonav.planning.references.longitudinal import pd_profile
from autonav.planning.references.sac_pd_reference_v29 import StableRearStopReference


from autonav.planning.references.stop import reference_stop_excess


from autonav.planning.references.stop import virtual_stop_excess


class RefinedCandidateReference(StableRearStopReference):
    proposal_version='pd-refined-candidate-experimental-v30'

    def goal_distance(self,e):
        return max(0.,super().goal_distance(e)-getattr(self,'stop_bound_correction',0.))

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver in (Maneuver.MERGE,Maneuver.AVOID):
            return pd_profile(speed,acceleration,desired,next_speed,remaining,jerk_budget=4.)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        self.stop_bound_correction=0.;refinements=0;bounds=[]
        proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver==Maneuver.STOP and e.stop_reasons=={'traffic'} and not e._map_stops():
            for _ in range(2):
                if detail.get('source')!='COMMAND_AWARE_REFERENCE':break
                reference_excess=reference_stop_excess(e,proposal)
                virtual_excess=virtual_stop_excess(e,proposal)
                bounds.append(dict(reference_excess_m=reference_excess,virtual_excess_m=virtual_excess))
                excess=max(reference_excess,virtual_excess)
                if excess<=1e-6:break
                self.stop_bound_correction+=excess+.003;refinements+=1
                proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver in (Maneuver.MERGE,Maneuver.AVOID):
            detail['generator_jerk_budget_mps3']=4.
        return proposal,dict(detail,action_semantics='pd_refined_candidate_experimental_v30',
            stop_bound_refinements=refinements,stop_bound_correction_m=self.stop_bound_correction,
            stop_bound_checks=bounds)
