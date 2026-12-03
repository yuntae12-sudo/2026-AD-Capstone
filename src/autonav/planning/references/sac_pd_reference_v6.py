"""Opt-in low-speed STOP geometry/residual conditioning; checks remain strict."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v5 import GoalAwareReference


class StopArrivalReference(GoalAwareReference):
    proposal_version='pd-stop-arrival-reference-experimental-v6'

    def make_points(self,e,distances):
        points,speeds=super().make_points(e,distances)
        ego=e.ego
        if e.command.draft.maneuver!=Maneuver.STOP or not .01<=ego.speed<2.:
            return points,speeds
        forward=ego.velocity/ego.speed;normal=np.array([-forward[1],forward[0]])
        curvature=float(ego.acceleration@normal/ego.speed**2)
        # Preserve measured initial lateral acceleration and then settle the
        # turn over distance. Do not force zero curvature at the actual anchor.
        length=max(.4,8.*abs(curvature)*ego.speed)
        lateral=curvature*length**2*(1-(1+distances/length)*np.exp(-distances/length))
        points=ego.position+distances[:,None]*forward+lateral[:,None]*normal
        return points,speeds

    def residual_offset(self,e,speeds,residual,forward,normal):
        if e.command.draft.maneuver==Maneuver.STOP and e.ego.speed<2.:
            gate=np.clip((speeds-.2)/1.8,0.,1.)**3
            return gate[:,None]*residual
        return super().residual_offset(e,speeds,residual,forward,normal)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_stop_arrival_reference_experimental_v6')
