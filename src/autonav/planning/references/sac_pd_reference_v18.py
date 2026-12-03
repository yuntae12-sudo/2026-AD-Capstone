"""Use the actual STOP boundary rather than exhausting a generator reserve."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference import PDAwareReference
from autonav.planning.references.sac_pd_reference_v17 import StopTrackingReference


class StopReserveReference(StopTrackingReference):
    proposal_version='pd-stop-reserve-experimental-v18'

    def desired_acceleration(self,e,desired):
        return PDAwareReference.desired_acceleration(self,e,desired)

    def settling_reserve_release(self,e):
        return bool(e.command.draft.maneuver==Maneuver.STOP and e.ego.speed<.5
                    and np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2])<1.)

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        # The old generator ended 0.3m before the commanded center even when
        # inside its valid stop band. Leave 0.05m instead during settling. This
        # does not move the STOP target or the checker boundary; full footprint
        # and PD checks still apply to every candidate.
        extra=.25 if self.settling_reserve_release(e) else 0.
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining+extra,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_stop_reserve_experimental_v18',
                             settling_generator_reserve_release_m=.25 if self.settling_reserve_release(e) else 0.)
