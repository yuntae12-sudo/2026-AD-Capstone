"""Unadopted low-speed KEEP restart within the existing finite mapped road."""
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference_v9 import EarlyStopReference
from autonav.planning.references.sac_command_reference_v3 import stop_approach_speed


class MapEndRestartReference(EarlyStopReference):
    proposal_version='pd-map-end-restart-reference-experimental-v10'

    def near_end_restart(self,e):
        s=project(e.route.center,e.ego.position)[0]
        return bool(e.command.draft.maneuver==Maneuver.KEEP and e.ego.speed<1.
                    and 0.<e.route.goal_s-s<4.)

    def map_end_reserve(self,e):
        # The 1.05m generator reserve stopped short of the route goal, which
        # already reserves vehicle half-length + 0.2m. At walking speed allow
        # the reference to reach that goal. The 0.1m road margin and full PD
        # footprint validation still decide whether any candidate is accepted.
        return .15 if self.near_end_restart(e) else super().map_end_reserve(e)

    def desired_speed(self,e,remaining,desired):
        if self.near_end_restart(e):
            return float(min(.5,e.command.draft.desired_speed_mps,
                             e.route.speed_limit(e.ego.position),stop_approach_speed(e)))
        return super().desired_speed(e,remaining,desired)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_map_end_restart_reference_experimental_v10')
