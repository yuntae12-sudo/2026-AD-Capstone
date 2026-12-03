"""Keep traffic STOP clearance while a rear vehicle is still approaching.

Observed deceleration is a prediction input, not a prerequisite for selecting
a point inside the already allowed STOP goal band. Map STOPs are excluded.
"""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v25 import ThresholdAlignedStopReference


class ApproachingRearStopReference(ThresholdAlignedStopReference):
    proposal_version='pd-approaching-rear-stop-experimental-v26'

    def rear_braking_traffic_stop(self,e):
        if (e.command.draft.maneuver!=Maneuver.STOP or e.stop_reasons!={'traffic'}
                or e._map_stops()):
            return False
        forward=np.array([np.cos(e.ego.yaw),np.sin(e.ego.yaw)])
        normal=np.array([-forward[1],forward[0]])
        return any(-30.<float((o.position-e.ego.position)@forward)<0.
                   and abs(float((o.position-e.ego.position)@normal))<=(e.ego.width+o.width)/2+.3
                   and float(o.velocity@forward)>.1 for o in e._check_objects())

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        detail.pop('rear_braking_traffic_stop',None)
        return proposal,dict(detail,action_semantics='pd_approaching_rear_stop_experimental_v26',
                             rear_approaching_traffic_stop=self.rear_braking_traffic_stop(e))
