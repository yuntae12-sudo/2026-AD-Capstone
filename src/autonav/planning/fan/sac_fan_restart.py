"""Opt-in kinematic restart reference for the seven-candidate diagnostic.

This is a hybrid planner experiment, not a correction of trained SAC weights.
It never changes the Gaussian policy, decoder, reward, safety checks or PD.
All candidates still require the ordinary full trajectory check.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from math import comb

import numpy as np

from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.environment.womd_control.interpolation import current_interpolation, knot_derivatives


@dataclass
class LowSpeedFanReference:
    enter_speed_mps: float = 0.1
    exit_speed_mps: float = 2.0
    max_reference_acceleration_mps2: float = 1.5
    max_reference_jerk_mps3: float = 18.0
    recover_reverse_paths: bool = False
    active: bool = field(default=False, init=False)
    command_key: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        values = [self.enter_speed_mps, self.exit_speed_mps,
                  self.max_reference_acceleration_mps2, self.max_reference_jerk_mps3]
        if (not np.isfinite(values).all()
                or not 0 < self.enter_speed_mps < self.exit_speed_mps
                or not 0 < self.max_reference_acceleration_mps2 <= 6
                or not 0 < self.max_reference_jerk_mps3 <= 20
                or type(self.recover_reverse_paths) is not bool):
            raise ValueError("invalid hybrid restart reference configuration")

    def center(self, environment, token, original):
        """Return a candidate and provenance, never an unchecked control input."""
        e = environment
        ego = e.planning_anchor(token)
        draft = e.command.draft
        key = token.episode_uid, e.command.command_id
        if key != self.command_key:
            self.active = False
            self.command_key = key
        if draft.maneuver not in (Maneuver.KEEP, Maneuver.FOLLOW):
            self.active = False
            return original, dict(source="SAC_MEAN", active=False)
        # Also cover braking before rest. Route tangents avoid classifying a
        # forward bend as reverse motion relative to the initial body heading.
        reverse_speed = None
        if self.recover_reverse_paths:
            points = np.vstack([ego.position, original.xy_world])
            tangents = e.route.project_many((points[1:] + points[:-1]) / 2)[2]
            reverse_speed = float(np.min(np.sum(np.diff(points, axis=0) * tangents, axis=1) / 0.1))
        reversing = reverse_speed is not None and reverse_speed < -0.01
        if ego.speed < self.enter_speed_mps or reversing:
            self.active = True
        elif ego.speed >= self.exit_speed_mps:
            self.active = False
        if not self.active:
            return original, dict(source="SAC_MEAN", active=False)

        forward = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
        normal = np.array([-forward[1], forward[0]])
        desired = min(draft.desired_speed_mps, e.route.speed_limit(ego.position), 15.0)
        if draft.maneuver == Maneuver.FOLLOW:
            if (e.target_cache is None or e.target_last_tick is None
                    or e.tick - e.target_last_tick > 2):
                return original, dict(source="SAC_MEAN", active=True,
                                      error="MISSING_FOLLOW_TARGET")
            target = e.target_cache
            position = target.position + target.velocity * (e.tick - e.target_last_tick) * 0.1
            gap = (project(e.route.center, position)[0]
                   - project(e.route.center, ego.position)[0]
                   - (ego.length + target.length) / 2)
            desired = max(0.0, min(desired, target.speed + 0.5 * (
                gap - draft.minimum_gap_m - draft.time_gap_s * ego.speed)))

        # Tiny measured lateral drift at rest must settle before a longitudinal
        # launch. proposal_from_world preserves the actual vector anchor.
        settling = ego.speed < 0.01 and (
            abs(ego.velocity @ normal) > 1e-6 or abs(ego.acceleration @ normal) > 1e-6)
        if settling:
            xy = np.repeat(ego.position[None], 30, axis=0)
            status = "SETTLING_MEASURED_LATERAL_DRIFT"
        else:
            distance = _forward_profile(
                float(ego.velocity @ forward), float(ego.acceleration @ forward),
                desired, self.max_reference_acceleration_mps2, self.max_reference_jerk_mps3)
            status = "OPTIMIZED_REFERENCE" if distance is not None else "INFEASIBLE_STATIONARY_CANDIDATE"
            if distance is None:
                # Zero future positions with nonzero measured velocity force
                # the interpolant to turn back to the anchor within one tick.
                # Preserve forward progression in the diagnostic candidate.
                # Saturated braking can still make its jerk invalid: the full
                # checker/fallback remains authoritative, never a fabricated pass.
                if self.recover_reverse_paths:
                    distance = max(float(ego.velocity @ forward), 0.) * np.arange(1, 31) * .1
                    status = "INFEASIBLE_FORWARD_COAST_CANDIDATE"
                else:
                    distance = np.zeros(30)
            tau = np.arange(1, 31) * 0.1
            lateral = (ego.velocity @ normal) * tau + 0.5 * (ego.acceleration @ normal) * tau**2
            xy = ego.position + distance[:, None] * forward + lateral[:, None] * normal
        proposal = e.proposal_from_world(
            xy, token, sequence="restart-center",
            model_version=("hybrid-reverse-recovery-reference-v4-coast" if self.recover_reverse_paths
                           else "hybrid-low-speed-forward-reference-v3"))
        return proposal, dict(
            source="LOW_SPEED_FORWARD_REFERENCE", active=True, profile_status=status,
            activation_reason="REVERSE_SAC_PATH" if reversing else "LOW_SPEED_OR_RECOVERY_HYSTERESIS",
            original_min_route_speed_mps=reverse_speed,
            desired_speed_mps=desired, settling_lateral_drift=bool(settling),
            original_endpoint_forward_m=float((original.xy_world[-1] - ego.position) @ forward),
            center_endpoint_forward_m=float((xy[-1] - ego.position) @ forward))


def _forward_profile(speed, acceleration, desired, acceleration_limit, jerk_limit):
    """Bound the common 1D interpolant; the full 2D/scene/PD check follows.

    Bernstein control point bounds cover each complete polynomial segment.
    The reference optimizes early speed for the common PD; it does not use Q.
    """
    from scipy.optimize import linprog

    matrices = _profile_matrices()
    upper = np.r_[np.full(150, max(desired, speed)),
                  np.full(120, max(acceleration_limit, acceleration)), np.full(90, jerk_limit)]
    lower = np.r_[np.zeros(150), np.full(120, min(-acceleration_limit, acceleration)),
                  np.full(90, -jerk_limit)]
    anchor = matrices[:, :2] @ np.array([speed, acceleration])
    matrix = matrices[:, 2:]
    # Use the selected interpolant, including the optional five-point trial.
    # A small progress preference breaks ties.
    from autonav.environment.womd_control.interpolation import first_knot_velocity_weights
    cost = -first_knot_velocity_weights().copy()
    cost[-1] -= 0.001
    result = linprog(cost, A_ub=np.vstack([matrix, -matrix]),
                     b_ub=np.r_[upper - anchor, anchor - lower],
                     bounds=[(0, None)] * 30, method="highs")
    return result.x if result.success else None


def _profile_matrices():
    return _profile_matrices_for(current_interpolation())


@lru_cache(maxsize=2)
def _profile_matrices_for(method):
    # Columns: actual initial velocity/acceleration, then 30 future positions.
    p = np.vstack([np.zeros(32), np.c_[np.zeros((30, 2)), np.eye(30)]])
    v0, a0 = np.zeros(32), np.zeros(32)
    v0[0], a0[1] = 1., 1.
    v, a = knot_derivatives(p, v0, a0, method)
    c = np.zeros((30, 6, 32))
    c[:, 0], c[:, 1], c[:, 2] = p[:-1], v[:-1] * 0.1, a[:-1] * 0.005
    rhs = np.stack([p[1:] - p[:-1] - v[:-1] * 0.1 - a[:-1] * 0.005,
                    (v[1:] - v[:-1]) * 0.1 - a[:-1] * 0.01,
                    (a[1:] - a[:-1]) * 0.01], axis=1)
    inverse = np.linalg.inv(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], float))
    c[:, 3:] = np.einsum("ij,tjk->tik", inverse, rhs)
    blocks = []
    for _ in (1, 2, 3):
        c = c[:, 1:] * np.arange(1, c.shape[1])[None, :, None] / 0.1
        degree = c.shape[1] - 1
        convert = np.array([[comb(k, i) / comb(degree, i) if i <= k else 0
                             for i in range(degree + 1)] for k in range(degree + 1)])
        blocks.append(np.einsum("ij,tjk->tik", convert, c).reshape(-1, 32))
    matrices = np.concatenate(blocks)
    matrices.flags.writeable = False
    return matrices
