"""Keep affine candidate models free of data-dependent waypoint edits.

Stationary-suffix alignment is nonlinear: aligning an x-only baseline and
adding independent y bases is not the same as aligning the final XY curve.
The complete proposal still goes through the unchanged execution alignment.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_raw = ContextVar('raw_candidate_interpolation', default=False)
_suffix = ContextVar('candidate_stationary_suffix', default=None)


def raw_candidate_model():
    return _raw.get()


def candidate_stationary_suffix():
    return _suffix.get()


@contextmanager
def linear_candidate_scope(stationary_suffix=None):
    token = _raw.set(True)
    suffix_token = _suffix.set(stationary_suffix)
    try:
        yield
    finally:
        _suffix.reset(suffix_token)
        _raw.reset(token)
