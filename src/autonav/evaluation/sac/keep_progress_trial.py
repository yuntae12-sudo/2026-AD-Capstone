"""Diagnostic current-lane front/rear bounds; unchanged prediction and checks."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_predictive_progress import CurrentRouteView, target_lane_progress_envelope
from autonav.planning.references.longitudinal import pd_bounded_profile


def install_current_lane_bounds(reference):
    original = reference.make_distances
    def distances(e, speed, acceleration, desired, next_speed, remaining, budget):
        reference.current_lane_bounds = None
        if e.command.draft.maneuver not in (Maneuver.KEEP, Maneuver.FOLLOW):
            return original(e, speed, acceleration, desired, next_speed, remaining, budget)
        bounds = target_lane_progress_envelope(CurrentRouteView(e), remaining)
        if not bounds.rear_count:
            return original(e, speed, acceleration, desired, next_speed, remaining, budget)
        result = pd_bounded_profile(speed, acceleration, desired, next_speed, remaining,
            e.memory, budget, longitudinal_kp=e.longitudinal_kp,
            minimum_positions=bounds.minimum, maximum_positions=bounds.maximum,
            velocity_ceiling=min(15.0, e.route.speed_limit(e.ego.position)))
        reference.current_lane_bounds = dict(rear_count=bounds.rear_count, front_count=bounds.front_count,
            minimum_m=bounds.minimum.tolist(), maximum_m=bounds.maximum.tolist(),
            feasible=result is not None,conflict_witness=bounds.conflict_witness())
        return result
    reference.make_distances = distances
    return reference
