"""Sample the low-speed threshold explicitly in the candidate lateral solve.

The fixed 2 ms solve grid can miss a curvature-rate maximum just above
0.01 m/s. The production checker and its threshold remain unchanged.
"""
import numpy as np
from autonav.planning.references.sac_lateral_profile import _trajectory, bounded_lateral_profile
from autonav.planning.references.sac_pd_reference_v24 import AlignedStopReference


from autonav.planning.references.lateral import low_speed_constraint_times


class ThresholdAlignedStopReference(AlignedStopReference):
    proposal_version='pd-threshold-aligned-stop-experimental-v25'

    def align_profile(self,e,distances):
        return bounded_lateral_profile(e,distances,
            extra_times=low_speed_constraint_times(e.ego,distances))

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_threshold_aligned_stop_experimental_v25')
