"""Unadopted FOLLOW gap response trial; unchanged physical/controller checks."""
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_reference_v15 import ConservativeStopSettlingReference


class FollowResponseReference(ConservativeStopSettlingReference):
    proposal_version = 'pd-follow-response-experimental-v16'

    def desired_speed(self, e, remaining, desired):
        if e.command.draft.maneuver != Maneuver.FOLLOW:
            return super().desired_speed(e, remaining, desired)
        target = e.target_cache
        if target is None or e.target_last_tick is None or e.tick-e.target_last_tick > 2:
            return 0.
        position = target.position + target.velocity * (e.tick-e.target_last_tick)*.1
        gap = (project(e.route.center, position)[0]
               - project(e.route.center, e.ego.position)[0]
               - (e.ego.length+target.length)/2)
        command = e.command.draft
        # Same requested 3m + 1.5s gap; only response to its error changes.
        error = gap-command.minimum_gap_m-command.time_gap_s*e.ego.speed
        return min(desired, max(0., target.speed+error))

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_follow_response_experimental_v16',
                              follow_gap_response_per_s=1.)
