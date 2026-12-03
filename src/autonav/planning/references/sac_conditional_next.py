"""Preserve feasible implicit-bound profiles; repair only a failed next anchor.

This is a static longitudinal feasibility witness, not recursive 2D safety.
Explicit-bound traffic STOP retains its previously validated treatment. Moving
envelopes are not extended beyond observations. The final checker is unchanged.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import numpy as np

from autonav.environment.womd_control.interpolation import first_knot_velocity_weights
from autonav.planning.references.sac_next_anchor import anchor_solver_scope, anchor_solver_state

_audit = ContextVar('conditional_next_anchor_audit', default=None)


@contextmanager
def conditional_next_scope(enabled=True):
    audit = [] if enabled else None
    token = _audit.set(audit)
    try:
        yield audit
    finally:
        _audit.reset(token)


def enabled():
    return _audit.get() is not None


def conditional_profile(p):
    from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile, pd_response_matrices
    audit = _audit.get()
    token = _audit.set(None)  # Never recursively extend the witness horizon.
    mode, reserve = anchor_solver_state()
    try:
        if p['velocity_ceiling'] is not None:
            with anchor_solver_scope(1 if mode else 0, position_reserve_m=0.):
                return pd_bounded_profile(**p)
        minimum, maximum = p['minimum_positions'], p['maximum_positions']
        static = ((minimum is None or np.all(np.asarray(minimum) == 0.))
                  and (maximum is None or np.all(np.asarray(maximum) == p['distance'])))
        with anchor_solver_scope(0):
            baseline = pd_bounded_profile(**p)
        if baseline is None or not static:
            audit.append(dict(status='NO_BASELINE' if baseline is None else 'MOVING_BOUND_UNCHANGED'))
            return baseline
        matrices = pd_response_matrices(p['speed'], p['memory'],
                                        longitudinal_kp=p['longitudinal_kp'])
        position, speed, acceleration = [float(m[0, 0] + m[0, 1:] @ baseline) for m in matrices]
        error = float(first_knot_velocity_weights() @ baseline) - p['speed']
        old = p['memory']
        derivative = .5*old.filtered_de_v + 5*(error-old.previous_e_v) if old.errors_valid else 0.
        memory = replace(old, previous_e_v=error, filtered_de_v=derivative,
                         last_a=acceleration, errors_valid=True, applied_control_valid=True)
        remaining = p['distance'] - position - reserve
        ceiling = max(p['speed'], p['desired']) + .5*max(p['acceleration'], 0.)**2 + .02
        with anchor_solver_scope(0, precise=True):
            witness = (None if remaining < 0. or speed < 0. else pd_bounded_profile(**dict(
                p, speed=speed, acceleration=acceleration, memory=memory,
                distance=remaining, first_reference=0., minimum_positions=None,
                maximum_positions=None, velocity_ceiling=ceiling)))
        if witness is not None:
            audit.append(dict(status='NEXT_MODEL_FEASIBLE_ORIGINAL_RETAINED'))
            return baseline
        with anchor_solver_scope(2):
            repaired = pd_bounded_profile(**dict(p, velocity_ceiling=ceiling))
        audit.append(dict(status='NEXT_MODEL_REPAIRED' if repaired is not None else 'NO_COUPLED_SOLUTION',
                          old_next_speed_mps=speed, old_next_acceleration_mps2=acceleration,
                          old_next_distance_m=remaining, position_roundoff_m=reserve))
        return repaired
    finally:
        _audit.reset(token)
