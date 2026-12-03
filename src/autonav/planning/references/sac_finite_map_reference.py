"""Separate conservative progress objectives from the finite-map solve bound.

The legacy 1.05 m generator reserve serves the approach speed objective, but
using it as a hard travel bound can make a valid stopping path infeasible.
Reuse the existing walking-speed 0.15 m generator reserve as candidate room,
while retaining the original speed objective and the full footprint checker.
"""
from contextvars import ContextVar
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times
from autonav.planning.references.sac_stationary_suffix import stationary_suffix_scope
from autonav.planning.references.sac_next_anchor import next_anchor_scope
from autonav.planning.references.sac_conditional_next import conditional_next_scope

_physical_launch = ContextVar('mapped_physical_launch_generation', default=False)

def physical_launch_enabled():
    return _physical_launch.get()


class FiniteMapReference:
    def __init__(self, reference, *, low_speed_next_anchor=False, conditional_next_anchor=False):
        self.reference = reference
        self.low_speed_next_anchor = low_speed_next_anchor
        self.conditional_next_anchor = conditional_next_anchor

    @property
    def active(self):
        return self.reference.active

    def center(self, environment, token, original):
        root = self.reference
        while hasattr(root, 'reference'):
            root = root.reference
        previous_distances, previous_points = root.make_distances, root.make_points
        owned_distances = 'make_distances' in vars(root)
        owned_points = 'make_points' in vars(root)
        evidence = []

        def distances(env, speed, acceleration, desired, next_speed, remaining, budget):
            conservative = previous_distances(
                env, speed, acceleration, desired, next_speed, remaining, budget)
            if conservative is not None:
                return conservative
            station = project(env.route.center, env.ego.position)[0]
            room = max(0., env.route.length - station - env.ego.length/2 - .15)
            if env.command.draft.maneuver == Maneuver.STOP:
                goal = project(env.route.center, env.command.draft.target_pose_world[:2])[0]
                room = min(room, max(0., goal - station - .3))
            room = max(remaining, room)
            evidence.append(dict(objective_distance_m=remaining, physical_distance_m=room,
                                 reason='CONSERVATIVE_BOUND_INFEASIBLE'))
            return previous_distances(
                env, speed, acceleration, desired, next_speed, room, budget)

        def points(env, profile):
            xy, speeds = previous_points(env, profile)
            if root.near_end_restart(env):
                # KEEP after STOP must retain the constraints used to shape
                # the predicted slow/stationary tail of a curved STOP path.
                shaped = pd_corridor_lateral_profile(env, profile,
                    extra_times=low_speed_constraint_times(env.ego, profile),
                    coordinate_jerk_limit=None, physical_limits=True,
                    map_bounded_knots=True, road_moving_threshold=.01)
                if shaped is not None:
                    xy = shaped
            return xy, speeds

        root.make_distances, root.make_points = distances, points
        physical_token = _physical_launch.set(True)
        position_roundoff = float(np.linalg.norm(
            np.spacing(np.abs(environment.ego.position).astype(np.float32)).astype(float)))
        # The additional implicit-bound witness fixes a walking-speed restart
        # at the finite map end. Applying it to high-speed lateral entry changes
        # an otherwise feasible optimum and regressed the 738 AVOID rollout.
        # Existing explicit-bound (traffic STOP) next-anchor behavior is retained.
        implicit_next = not self.low_speed_next_anchor or root.near_end_restart(environment)
        try:
            with conditional_next_scope(self.conditional_next_anchor) as next_audit, stationary_suffix_scope(), next_anchor_scope(
                    include_implicit_ceiling=implicit_next,
                    position_reserve_m=position_roundoff if implicit_next else 0.):
                proposal, detail = self.reference.center(environment, token, original)
        finally:
            _physical_launch.reset(physical_token)
            if owned_distances:
                root.make_distances = previous_distances
            else:
                del root.make_distances
            if owned_points:
                root.make_points = previous_points
            else:
                del root.make_points
        return proposal, dict(detail, finite_map_generation=(
                                  'physical_room_conditional_next_v3' if self.conditional_next_anchor
                                  else 'physical_room_scoped_next_v2' if self.low_speed_next_anchor
                                  else 'physical_room_consistent_suffix_v1'),
                              generator_physical_bounds=evidence,
                              next_anchor_position_roundoff_m=position_roundoff if implicit_next else 0.,
                              implicit_next_anchor_active=implicit_next,
                              conditional_next_anchor_audit=next_audit,
                              launch_jerk_cap='ordinary_budget_with_physical_lateral_constraints')
