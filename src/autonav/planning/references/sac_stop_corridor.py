"""STOP candidate geometry constrained by the same mapped footprint as AVOID.

The earlier STOP lateral objective tracked the centerline with curvature bounds
but omitted the mapped footprint and virtual PD constraints. A centerline
correction near a road edge can rotate a long vehicle out of the road. Keep
the original anchor, longitudinal profile, target and final checker unchanged.
"""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times


class StopCorridorReference:
    def __init__(self, reference, *, moving_heading=False):
        self.reference = reference
        self.moving_heading = moving_heading

    @property
    def active(self):
        return self.reference.active

    def center(self, environment, token, original):
        if environment.command.draft.maneuver != Maneuver.STOP:
            return self.reference.center(environment, token, original)
        root = self.reference
        while hasattr(root, 'reference'):
            root = root.reference
        previous = root.align_profile
        owned = 'align_profile' in vars(root)

        def mapped_profile(env, distances):
            return pd_corridor_lateral_profile(
                env, distances,
                extra_times=low_speed_constraint_times(env.ego, distances),
                coordinate_jerk_limit=None, physical_limits=True,
                map_bounded_knots=True,
                # The checker uses moving heading at >=0.01 m/s. Omitting
                # footprint rows below 0.05 left a gap at the end of a stop.
                road_moving_threshold=.01 if self.moving_heading else .05)

        root.align_profile = mapped_profile
        try:
            proposal, detail = self.reference.center(environment, token, original)
        finally:
            if owned:
                root.align_profile = previous
            else:
                del root.align_profile
        return proposal, dict(detail, stop_geometry=(
            'mapped_moving_heading_v2' if self.moving_heading else 'mapped_footprint_pd_v1'))
