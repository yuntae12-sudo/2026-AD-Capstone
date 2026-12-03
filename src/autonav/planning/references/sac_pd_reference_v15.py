"""STOP distance/settling fixes with the original generator jerk headroom."""
from autonav.planning.references.sac_pd_reference_v14 import StopSettlingReference


class ConservativeStopSettlingReference(StopSettlingReference):
    proposal_version='pd-conservative-stop-settling-experimental-v15'

    def stop_profile_budget(self,e,budget):
        return budget

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_conservative_stop_settling_experimental_v15')
