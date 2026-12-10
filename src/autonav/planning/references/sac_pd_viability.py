"""Opt-in one-step feasibility check for a static longitudinal stopping bound.

This is a candidate model, not an invariant-set or 2D safety certificate.
Moving obstacle envelopes are deliberately unsupported; full checks remain
authoritative. No safety limits, rewards, policy samples or PD gains change.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import numpy as np
from autonav.planning.interpolation import first_knot_velocity_weights

_audit = ContextVar('pd_one_step_audit', default=None)


@contextmanager
def one_step_scope():
    history=[];token=_audit.set(history)
    try:
        yield history
    finally:
        _audit.reset(token)


def enabled():
    return _audit.get() is not None


def refine_static_profile(profile, parameters, *, pd_bounded_profile, pd_response_matrices):
    """Use the caller's solver while keeping this constraint independent of its caller."""
    history=_audit.get()
    if history is None:return profile
    p=parameters
    lower=p['minimum_positions'];upper=p['maximum_positions']
    # A moving bound needs a new prediction at t+0.1, which a 1D helper does
    # not have. Do not invent a fourth-second obstacle trajectory here.
    if ((lower is not None and np.any(np.asarray(lower)!=0.))
            or (upper is not None and not np.all(np.asarray(upper)==p['distance']))):
        history.append(dict(status='MOVING_ENVELOPE_NOT_SUPPORTED'))
        return profile
    matrices=pd_response_matrices(p['speed'],p['memory'],longitudinal_kp=p['longitudinal_kp'])

    def future(candidate):
        position,speed,acceleration=[float(m[0,0]+m[0,1:]@candidate) for m in matrices]
        error=float(first_knot_velocity_weights()@candidate)-p['speed']
        old=p['memory']
        derivative=.5*old.filtered_de_v+5*(error-old.previous_e_v) if old.errors_valid else 0.
        memory=replace(old,previous_e_v=error,filtered_de_v=derivative,last_a=acceleration,
                       errors_valid=True,applied_control_valid=True)
        remaining=p['distance']-position
        info=dict(next_speed_mps=speed,next_acceleration_mps2=acceleration,next_distance_m=remaining)
        if remaining<0 or speed < -1e-7:return False,info
        arguments=dict(p,speed=max(0.,speed),acceleration=acceleration,memory=memory,
            first_reference=0.,distance=remaining,
            minimum_positions=None if lower is None else np.zeros(30),
            maximum_positions=None if upper is None else np.full(30,remaining))
        return pd_bounded_profile(**arguments) is not None,info

    # Disable the hook while checking the next LP and solving the alternative.
    # This is one-step lookahead, never recursively unbounded optimization.
    token=_audit.set(None)
    try:
        feasible,before=future(profile)
        if feasible:
            history.append(dict(status='NEXT_MODEL_FEASIBLE',before=before))
            return profile
        braking=pd_bounded_profile(**dict(p,first_reference=0.))
        feasible,after=(False,None) if braking is None else future(braking)
        if feasible:
            history.append(dict(status='BRAKING_RESTORES_NEXT_MODEL',before=before,after=after))
            return braking
        history.append(dict(status='NO_FEASIBLE_BRAKING_ALTERNATIVE',before=before,after=after))
        return profile
    finally:
        _audit.reset(token)
