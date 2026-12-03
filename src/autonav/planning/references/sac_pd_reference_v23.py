"""Comparison of additional rear clearance inside the existing STOP goal band."""
from autonav.planning.references.sac_pd_reference_v22 import TrafficStopLaunchReference


class TrafficStopClearanceReference(TrafficStopLaunchReference):
    proposal_version='pd-traffic-stop-clearance-experimental-v23'
    traffic_goal_offset_m=.85

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_traffic_stop_clearance_experimental_v23')
