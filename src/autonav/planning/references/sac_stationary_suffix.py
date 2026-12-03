"""Candidate constraints for the execution interpolant's stationary regime.

A fixed-suffix affine model is valid only if the submitted, unaligned XY
knots satisfy the existing execution gate. Otherwise the lateral optimizer
can leave its unconstrained tail moving and execution selects another suffix.
These rows constrain generation, never the final interpolation or checker.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from autonav.environment.womd_control.interpolation import knot_derivatives
from autonav.planning.references.sac_linear_model import candidate_stationary_suffix

_enabled = ContextVar('candidate_suffix_gate', default=False)


@contextmanager
def stationary_suffix_scope():
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def stationary_suffix_constraints(distances, ego):
    """Return lateral LP rows, or None if the fixed x profile cannot match.

    The gate uses raw knot derivatives, not the already aligned model. Its
    Euclidean limits leave the lateral component only the budget remaining
    after the fixed longitudinal component. An earlier suffix can still be
    selected; the existing regime reconciliation and full checker catch that.
    """
    suffix = candidate_stationary_suffix()
    if not _enabled.get() or suffix is None:
        return [], []
    first, use_anchor = suffix
    positions = np.r_[0., distances]
    velocity, acceleration = knot_derivatives(positions, 0., 0.)
    basis = np.vstack([np.zeros(30), np.eye(30)])
    velocity_matrix, acceleration_matrix = knot_derivatives(
        basis, np.zeros(30), np.zeros(30))
    anchor = 0 if use_anchor else first
    delta = positions[first:] - positions[anchor]
    delta_matrix = basis[first:] - basis[anchor]
    rows, bounds = [], []
    # Exact existing Trajectory stationary gate (m, m/s, m/s^2).
    for x, matrix, limit in [
        (velocity[first:], velocity_matrix[first:], .001),
        (acceleration[first:], acceleration_matrix[first:], .01),
        (delta, delta_matrix, .001),
    ]:
        # Reserve HiGHS' default primal feasibility tolerance plus World-XY
        # cancellation error. A solution exactly at .01 became .01000000014
        # after translation and selected a different execution suffix.
        roundoff = (64*np.finfo(float).eps*max(1., np.max(abs(ego.position)))
                    * np.sum(abs(matrix), axis=1))
        guarded = limit - 1e-7 - roundoff
        if np.any(abs(x) > guarded):
            return None
        available = np.sqrt(np.maximum(0., guarded**2 - x*x))
        rows.extend([matrix, -matrix])
        bounds.extend([available, available])
    return rows, bounds
