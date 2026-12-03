"""Unadopted smooth, curvature-constrained mapped-end launch candidate."""
from autonav.planning.references.sac_pd_reference_v18 import StopReserveReference
from autonav.planning.references.sac_lateral_profile import bounded_lateral_profile


class CurvedLaunchReference(StopReserveReference):
    proposal_version='pd-curved-launch-experimental-v19'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        from autonav.planning.references.sac_finite_map_reference import physical_launch_enabled
        # The old cap compensated for unconstrained curved XY. The finite-map
        # trial supplies mapped/PD/physical lateral constraints and retains the
        # ordinary generator budget; the full 20 m/s^3 checker is unchanged.
        if self.near_end_restart(e) and not physical_launch_enabled():
            budget=min(budget,4.)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def make_points(self,e,distances):
        points,speeds=super().make_points(e,distances)
        if self.near_end_restart(e):
            shaped=bounded_lateral_profile(e,distances)
            if shaped is not None:
                points=shaped
        return points,speeds

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_curved_launch_experimental_v19',
            low_speed_curved_launch=self.near_end_restart(e))
