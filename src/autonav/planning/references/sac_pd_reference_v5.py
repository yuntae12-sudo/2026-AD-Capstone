"""Unadopted FOLLOW and STOP-goal candidate objectives; never bypass checks."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference import PDAwareReference
from autonav.planning.references.sac_command_reference_v3 import stop_approach_speed


class GoalAwareReference(PDAwareReference):
    extended_commands=True
    straight_launch=True
    proposal_version='pd-goal-aware-reference-experimental-v5'

    def desired_speed(self,e,remaining,desired):
        mode=e.command.draft.maneuver
        if mode==Maneuver.STOP:
            # Receding-horizon PD reaches less deceleration than the geometric
            # comfort bound. Start braking earlier; never enlarge that bound.
            deceleration=min(.8,e.settings['stop_comfort_decel_mps2'])
            desired=min(desired,np.sqrt(2.*deceleration*max(0.,remaining)))
            distance=np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2])
            if distance<=.6*e.settings['stop_position_tolerance_m']:desired=0.
        elif mode==Maneuver.FOLLOW:
            target=e.target_cache
            if target is None or e.target_last_tick is None or e.tick-e.target_last_tick>2:
                return 0.  # candidate only: missing target still fails its contract
            p=target.position+target.velocity*(e.tick-e.target_last_tick)*.1
            s=project(e.route.center,e.ego.position)[0]
            gap=project(e.route.center,p)[0]-s-(e.ego.length+target.length)/2
            draft=e.command.draft
            desired=min(desired,max(0.,target.speed+.5*(gap-draft.minimum_gap_m-draft.time_gap_s*e.ego.speed)))
        elif mode==Maneuver.KEEP:
            desired=min(desired,stop_approach_speed(e))
        return desired

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_goal_aware_reference_experimental_v5',
                             rule_assistance=True,not_a_learned_policy_improvement=True)
