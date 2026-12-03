"""Quintic trajectory construction, sampling and cached derivatives."""

from autonav.contracts.planning import DT, WaypointProposal
from autonav.planning.interpolation import (
    current_interpolation,
    knot_derivatives,
    validate_interpolation,
)
import numpy as np


class Trajectory:
    def __init__(self, proposal: WaypointProposal, *, interpolation_method=None, align_stationary_suffix=True,
                 model_stationary_suffix=None):
        self.stationary_alignment_enabled = bool(align_stationary_suffix)
        self.interpolation_method = validate_interpolation(current_interpolation() if interpolation_method is None else interpolation_method)
        self.proposal = proposal
        self.start = proposal.generated_tick * DT
        self.end = self.start + 3.0
        p = np.vstack([proposal.anchor_world_xy, proposal.xy_world]).copy()
        v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                proposal.anchor_acceleration_world, self.interpolation_method)
        # Only a terminal near-stationary suffix may be aligned (<= 1 mm).
        self.edited_indices = ()
        self.max_edit_m = 0.0
        if model_stationary_suffix is not None:
            # An affine model of one already observed alignment regime. This
            # is solver-only; environment._check rejects unaligned models.
            first, use_anchor = model_stationary_suffix
            if self.stationary_alignment_enabled or not 1 <= first <= 28:
                raise ValueError('fixed suffix is only valid for candidate models')
            old = p[first:].copy()
            p[first:] = p[0] if use_anchor else p[first]
            v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                    proposal.anchor_acceleration_world, self.interpolation_method)
            v[first:], a[first:] = 0, 0
            self.edited_indices = tuple(range(first, 31))
            self.max_edit_m = float(np.max(np.linalg.norm(old-p[first:], axis=1)))
        for first in range(1, 29) if self.stationary_alignment_enabled else ():
            if np.max(np.linalg.norm(p[first:] - p[first], axis=1)) <= 0.001:
                # A short spatial suffix is not necessarily stationary: a
                # braking curve can still have nonzero velocity/acceleration.
                # Snapping that suffix and forcing its derivatives to zero
                # introduces an artificial jerk spike at its entrance.
                # Align numerical rest only; otherwise preserve the proposal.
                if (np.max(np.linalg.norm(v[first:], axis=1)) > 0.001
                        or np.max(np.linalg.norm(a[first:], axis=1)) > 0.01):
                    continue
                old = p[first:].copy()
                if (
                    first == 1
                    and np.max(np.linalg.norm(p[1:] - p[0], axis=1)) <= 0.001
                    and np.linalg.norm(v[0]) <= 0.001
                    and np.linalg.norm(a[0]) <= 0.01
                ):
                    p[first:] = p[0]
                else:
                    p[first:] = p[first]
                self.max_edit_m = float(np.max(np.linalg.norm(old - p[first:], axis=1)))
                self.edited_indices = tuple(range(first, 31))
                # Recompute the neighboring finite difference after editing.
                v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                        proposal.anchor_acceleration_world, self.interpolation_method)
                v[first:], a[first:] = 0, 0
                break
        c = np.zeros((30, 2, 6), np.float64)
        c[:, :, 0], c[:, :, 1], c[:, :, 2] = p[:-1], v[:-1] * DT, a[:-1] * DT**2 / 2
        rhs = np.stack(
            [
                p[1:] - p[:-1] - v[:-1] * DT - a[:-1] * DT**2 / 2,
                (v[1:] - v[:-1]) * DT - a[:-1] * DT**2,
                (a[1:] - a[:-1]) * DT**2,
            ],
            axis=-1,
        )
        inverse = np.linalg.inv(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], float))
        c[:, :, 3:] = rhs @ inverse.T
        self.coefficients = c

    def evaluate(self, times, derivative=0):
        times = np.asarray(times, np.float64)
        if np.any(times < self.start - 1e-9) or np.any(times > self.end + 1e-9):
            raise ValueError("trajectory extrapolation forbidden")
        t = np.clip((times - self.start) / DT, 0, 30)
        i = np.minimum(np.floor(t).astype(int), 29)
        z = t - i
        coefficients = self.coefficients[i].copy()
        for _ in range(derivative):
            coefficients = (
                coefficients[..., 1:] * np.arange(1, coefficients.shape[-1]) / DT
            )
        return np.sum(
            coefficients * z[..., None, None] ** np.arange(coefficients.shape[-1]),
            axis=-1,
        )

    def yaw(self, time):
        return float(self.yaws(np.array([time], np.float64))[0])

    def yaws(self, times):
        times = np.asarray(times, np.float64)
        velocity = self.evaluate(times, 1)
        # Body heading is independent of the measured vx/vy anchor. Below the
        # contract's moving-heading threshold, tiny drift must not rotate the
        # vehicle OBB. Preserve the velocity/acceleration vectors unmodified;
        # only heading carries the last valid heading (or actual anchor yaw).
        moving = np.linalg.norm(velocity, axis=-1) >= 0.01
        result = np.arctan2(velocity[:, 1], velocity[:, 0])
        indices = np.flatnonzero(~moving)
        if len(indices):
            previous = times[indices, None] - np.arange(1, 32) * DT
            past_velocity = self.evaluate(np.maximum(previous, self.start), 1)
            valid = (previous >= self.start - 1e-9) & (
                np.linalg.norm(past_velocity, axis=-1) >= 0.01
            )
            most_recent = np.argmax(valid, axis=1)
            chosen = past_velocity[np.arange(len(indices)), most_recent]
            result[indices] = np.where(
                valid.any(axis=1),
                np.arctan2(chosen[:, 1], chosen[:, 0]),
                self.proposal.anchor_yaw,
            )
        return result
