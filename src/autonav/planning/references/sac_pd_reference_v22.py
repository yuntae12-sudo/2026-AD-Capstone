"""Traffic STOP profile retains progress toward a new, more distant goal."""
from autonav.planning.references.sac_pd_reference_v18 import StopReserveReference
from autonav.planning.references.sac_pd_reference_v20 import TrafficStopReference


class TrafficStopLaunchReference(TrafficStopReference):
    proposal_version = 'pd-traffic-stop-launch-experimental-v22'

    def desired_speed(self, e, remaining, desired):
        ordinary = StopReserveReference.desired_speed(self, e, remaining, desired)
        if not self.rear_braking_traffic_stop(e):
            return ordinary
        if getattr(self, 'settling_stop_key', None) == (e.episode_uid, e.command.command_id):
            return 0.
        # v²/(2d) is a braking target; at rest it is zero regardless of how
        # far away a newly issued goal lies. Keep the ordinary approach target
        # so that a subsequent traffic STOP can advance before stopping again.
        return max(ordinary, super().desired_speed(e, remaining, desired))

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_traffic_stop_launch_experimental_v22')
