"""Unadopted walking-speed launch with less longitudinal jerk."""
from autonav.planning.references.sac_pd_reference_v20 import TrafficStopReference


class GentleLaunchReference(TrafficStopReference):
    proposal_version = 'pd-gentle-launch-experimental-v21'

    def desired_speed(self, e, remaining, desired):
        value = super().desired_speed(e, remaining, desired)
        return min(.3, value) if self.near_end_restart(e) else value

    def make_distances(self, e, speed, acceleration, desired, next_speed, remaining, budget):
        if self.near_end_restart(e):
            budget = min(budget, 1.)
        return super().make_distances(e, speed, acceleration, desired, next_speed, remaining, budget)

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_gentle_launch_experimental_v21',
                              gentle_launch=self.near_end_restart(e))
