"""Comparison-only KEEP generation using the checker's existing rear forecast.

The cruise objective, prediction model, PD and acceptance limits are unchanged.
When a predicted rear requires positive progress, constrain both reference and
virtual PD positions as already done for lateral maneuvers. A feasible solver
result still requires the full seven-candidate safety checker.
"""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_current_lane_progress import CurrentRouteView
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_predictive_avoid_reference import MapBoundedAvoidReference
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope


class KeepForecastReference(MapBoundedAvoidReference):
    def make_distances(self, e, speed, acceleration, desired, next_speed, remaining, budget):
        # Post-lateral KEEP already uses the forecast envelope. Preserve that
        # implementation, as well as every other command's objective/constraints.
        if e.command.draft.maneuver != Maneuver.KEEP or self.continuing(e):
            return super().make_distances(e, speed, acceleration, desired, next_speed, remaining, budget)
        bounds = target_lane_progress_envelope(CurrentRouteView(e), remaining)
        if not bounds.rear_count or not np.any(bounds.minimum > 0.):
            return super().make_distances(e, speed, acceleration, desired, next_speed, remaining, budget)
        result = pd_bounded_profile(speed, acceleration, desired, next_speed, remaining, e.memory, budget,
            longitudinal_kp=e.longitudinal_kp, minimum_positions=bounds.minimum,
            maximum_positions=bounds.maximum)
        self.keep_forecast_bounds = dict(active=True, feasible=result is not None,
            minimum_m=bounds.minimum.tolist(), maximum_m=bounds.maximum.tolist(),
            rear_count=bounds.rear_count, front_count=bounds.front_count,
            desired_speed_mps=desired, requested_first_reference_mps=next_speed)
        return result

    def center(self, e, token, original):
        self.keep_forecast_bounds = dict(active=False)
        proposal, detail = super().center(e, token, original)
        return proposal, dict(detail, keep_forecast_generation='checker_forecast_v1',
                              keep_forecast_bounds=self.keep_forecast_bounds)
