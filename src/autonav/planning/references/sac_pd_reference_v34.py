"""Candidate speed stays steady until the commanded AVOID lane is occupied."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v33 import CorridorLateralReference


class AvoidEntryReference(CorridorLateralReference):
    proposal_version = 'pd-avoid-entry-experimental-v34'

    def desired_speed(self, e, remaining, desired):
        value = super().desired_speed(e, remaining, desired)
        ego = e.ego
        if e.command.draft.maneuver == Maneuver.AVOID and not e.target_route.contains(
                ego.position, ego.yaw, ego.length, ego.width, .1):
            # Do not accelerate toward the obstacle while still crossing into
            # the commanded lane. A stopped ego retains a finite launch target.
            value = min(value, max(1.5, ego.speed))
        return value

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_avoid_entry_experimental_v34')
