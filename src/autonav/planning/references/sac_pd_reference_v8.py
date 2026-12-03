"""Unadopted STOP approach objective, separate from map-end cruise slowdown."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v7 import HorizonResidualReference
from autonav.planning.references.sac_command_reference_v3 import stop_approach_speed


class StopApproachReference(HorizonResidualReference):
    proposal_version='pd-stop-approach-reference-experimental-v8'
    approach_deceleration_mps2=.8

    def desired_speed(self,e,remaining,desired):
        if e.command.draft.maneuver!=Maneuver.STOP:
            return super().desired_speed(e,remaining,desired)
        distance=float(np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]))
        tolerance=e.settings['stop_position_tolerance_m']
        # The old remaining_map / 5 cruise cap could converge to rest before
        # entering the stop tolerance. Use the actual STOP objective instead.
        # The same bounded profile and full virtual-PD/road/stop checks remain.
        target=min(10.,e.route.speed_limit(e.ego.position),stop_approach_speed(e),
                   np.sqrt(2.*min(self.approach_deceleration_mps2,e.settings['stop_comfort_decel_mps2'])*max(0.,remaining)),
                   .8*max(0.,distance-.5*tolerance))
        return 0. if distance<=.6*tolerance else float(target)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_stop_approach_reference_experimental_v8')
