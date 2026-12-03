"""Unadopted earlier STOP braking for the measured fixed-PD response."""
from autonav.planning.references.sac_pd_reference_v8 import StopApproachReference


class EarlyStopReference(StopApproachReference):
    proposal_version='pd-early-stop-reference-experimental-v9'
    # The bounded-reference/fixed-PD replanning experiment requests -2 m/s²
    # but settles near -0.94. Reserve approach headroom instead of assuming the
    # configured 2 m/s² comfort deceleration is actually delivered immediately.
    # This is a candidate objective, not a changed controller or safety limit.
    approach_deceleration_mps2=.45

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_early_stop_reference_experimental_v9',
                             approach_deceleration_mps2=self.approach_deceleration_mps2)
