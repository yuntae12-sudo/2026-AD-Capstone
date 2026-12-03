"""Versioned knot derivatives shared by execution and candidate optimization.

The five-point method is an owner-authorized comparison, not the baseline.
Scoped selection is task/thread local; cached linear models key on the version.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import numpy as np

BASELINE = 'central_three_point_v1'
FIVE_POINT = 'local_five_point_v1'
_current = ContextVar('trajectory_interpolation', default=BASELINE)


def current_interpolation():
    return _current.get()


def validate_interpolation(method):
    if method not in (BASELINE, FIVE_POINT):
        raise ValueError('unsupported trajectory interpolation: ' + str(method))
    return method


@contextmanager
def interpolation_scope(method):
    token = _current.set(validate_interpolation(method))
    try:
        yield
    finally:
        _current.reset(token)


@lru_cache(maxsize=1)
def _five_point_weights():
    velocity = np.zeros((31, 31)); acceleration = np.zeros((31, 31))
    for i in range(1, 31):
        start = min(max(i-2, 0), 26)
        indices = np.arange(start, start+5)
        offsets = (indices-i)*.1
        inverse = np.linalg.inv(offsets[:, None]**np.arange(5))
        velocity[i, indices] = inverse[1]
        acceleration[i, indices] = 2*inverse[2]
    velocity.flags.writeable = acceleration.flags.writeable = False
    return velocity, acceleration


def knot_derivatives(p, initial_velocity, initial_acceleration, method=None):
    method = validate_interpolation(current_interpolation() if method is None else method)
    if method == BASELINE:
        v, a = np.zeros_like(p), np.zeros_like(p)
        v[1:30] = (p[2:]-p[:-2])/.2
        a[1:30] = (p[2:]-2*p[1:30]+p[:-2])/.1**2
        v[30] = (3*p[30]-4*p[29]+p[28])/.2
        a[30] = (p[30]-2*p[29]+p[28])/.1**2
    else:
        wv, wa = _five_point_weights()
        # Translation invariance avoids amplifying large World coordinates.
        relative = p-p[0]
        v, a = wv@relative, wa@relative
    v[0], a[0] = initial_velocity, initial_acceleration
    return v, a


def first_knot_velocity_weights():
    """Velocity at t=0.1 as a linear function of 30 relative positions.

    The central-three-point formula is 5*p[2]; five-point interpolation has
    different coefficients. Candidate objectives must use the executed model.
    """
    return _first_knot_velocity_weights(current_interpolation())


@lru_cache(maxsize=2)
def _first_knot_velocity_weights(method):
    positions = np.vstack([np.zeros(30), np.eye(30)])
    weights = knot_derivatives(positions, np.zeros(30), np.zeros(30), method)[0][1]
    weights.flags.writeable = False
    return weights
