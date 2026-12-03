"""Unadopted uniform residual attenuation for a predicted low-speed horizon."""
import numpy as np
from autonav.planning.references.sac_pd_reference_v6 import StopArrivalReference


class HorizonResidualReference(StopArrivalReference):
    proposal_version='pd-horizon-residual-reference-experimental-v7'

    def residual_offset(self,e,speeds,residual,forward,normal):
        # Pointwise gains differentiate the speed profile as well as the SAC
        # residual, creating extra jerk/curvature-rate during braking. A single
        # gain preserves its temporal shape and shrinks it before a future stop.
        gain=float(np.clip((np.min(speeds)-.2)/1.8,0.,1.)**3)
        return gain*residual

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_horizon_residual_experimental_v7',
                             residual_attenuation='uniform_over_predicted_horizon')
