"""Sample the low-speed threshold explicitly in the candidate lateral solve.

The fixed 2 ms solve grid can miss a curvature-rate maximum just above
0.01 m/s. The production checker and its threshold remain unchanged.
"""
import numpy as np
from autonav.planning.references.sac_lateral_profile import _trajectory, bounded_lateral_profile
from autonav.planning.references.sac_pd_reference_v24 import AlignedStopReference


def low_speed_constraint_times(ego,distances):
    forward=(ego.velocity/ego.speed if ego.speed>=.01
             else np.array([np.cos(ego.yaw),np.sin(ego.yaw)]))
    # Nonstationary auxiliary y prevents terminal snapping of the x polynomial.
    # This trajectory is used only to locate constraint times, never for driving.
    base=_trajectory(distances,.01*np.arange(1,31)*.1,
                     [ego.velocity@forward,.01],[ego.acceleration@forward,0.])
    times=[]
    for index,c in enumerate(base.coefficients):
        velocity=c[0,1:]*np.arange(1,6)/.1
        for threshold in (.0095,.01,.0105,.012,.015,.02):
            equation=velocity.copy();equation[0]-=threshold
            for root in np.polynomial.polynomial.polyroots(equation):
                if abs(root.imag)<1e-8 and 0<=root.real<=1:
                    times.extend(np.clip((index+root.real)*.1+np.array([-1e-6,0,1e-6]),0,3))
    return tuple(np.unique(times))


class ThresholdAlignedStopReference(AlignedStopReference):
    proposal_version='pd-threshold-aligned-stop-experimental-v25'

    def align_profile(self,e,distances):
        return bounded_lateral_profile(e,distances,
            extra_times=low_speed_constraint_times(e.ego,distances))

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_threshold_aligned_stop_experimental_v25')
