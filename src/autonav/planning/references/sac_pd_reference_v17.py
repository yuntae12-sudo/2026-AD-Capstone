"""STOP terminal braking and steering during a future low-speed launch trial."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference import curve_positions
from autonav.planning.references.sac_pd_reference_v15 import ConservativeStopSettlingReference


class StopTrackingReference(ConservativeStopSettlingReference):
    proposal_version = 'pd-stop-tracking-experimental-v17'

    def desired_acceleration(self, e, desired):
        wanted = super().desired_acceleration(e, desired)
        if e.command.draft.maneuver == Maneuver.STOP:
            distance = float(np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]))
            if distance <= 1.5 and e.ego.speed < 1.5:
                # A speed-error target alone approaches zero asymptotically,
                # exhausting the remaining distance before reaching rest.
                # Stop inside the existing 1m band, not past the stop boundary.
                braking = e.ego.speed**2/(2*max(distance-.55, .05))
                wanted = min(wanted, -min(2., braking))
        return wanted

    def make_points(self, e, distances):
        # Preserve the existing settling treatment for a braking/slow horizon.
        # An initially slow car may accelerate above 2m/s within this horizon;
        # holding that entire future path straight prevents recovery on a bend.
        if e.ego.speed < 2. and (distances[-1]-distances[-3])/.2 > 2.:
            return curve_positions(e, distances, allow_launch_turn=True)
        return super().make_points(e, distances)

    def center(self, e, token, original):
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, action_semantics='pd_stop_tracking_experimental_v17')
