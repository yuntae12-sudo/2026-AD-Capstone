"""Keep a qualifying STOP settled while the unchanged dwell timer completes."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v13 import StopJerkHeadroomReference


class StopSettlingReference(StopJerkHeadroomReference):
    proposal_version='pd-stop-settling-experimental-v14'

    def desired_speed(self,e,remaining,desired):
        key=(e.episode_uid,e.command.command_id)
        if e.command.draft.maneuver==Maneuver.STOP:
            distance=float(np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]))
            within=distance<=e.settings['stop_position_tolerance_m']
            if within and e.ego.speed<=e.settings['stop_speed_tolerance_mps']:
                self.settling_stop_key=key
            if within and getattr(self,'settling_stop_key',None)==key:
                # Do not accelerate toward the middle of an already satisfied
                # position band and reset the completion dwell with speed >0.2.
                # This changes only the candidate objective, never completion.
                return 0.
        self.settling_stop_key=None
        return super().desired_speed(e,remaining,desired)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_stop_settling_experimental_v14',
            settling_stop=bool(getattr(self,'settling_stop_key',None)==(e.episode_uid,e.command.command_id)))
