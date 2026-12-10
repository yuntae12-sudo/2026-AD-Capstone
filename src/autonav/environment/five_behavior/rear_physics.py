"""Discrete speed/acceleration/jerk feasibility for the existing rear IDM limits."""
import jax.numpy as jnp
from autonav.contracts.planning import DT


def bounded_rear_speed(speed, previous_acceleration, desired_acceleration, dt=DT):
    """Keep a feasible stop reachable while bounding the current acceleration.

    With jerk step h=20*DT, braking magnitude b needs n=ceil(b/h)
    negative-acceleration steps to release: DT*(n*b-h*n*(n-1)/2).
    Invert that speed loss to bound b before a final speed clamp would violate
    jerk. This uses current speed and the existing limits, not future traffic.

    An already infeasible recorded history is not repaired or hidden: retain
    the original bounded fallback and return feasible=False for diagnostics.
    """
    h=20.*dt
    v=jnp.maximum(speed,0.)
    n=jnp.maximum(1.,jnp.ceil((jnp.sqrt(1.+8.*v/(dt*h))-1.)/2.))
    braking_limit=(v/dt+h*n*(n-1.)/2.)/n
    lower=jnp.maximum(jnp.maximum(-6.,previous_acceleration-h),-braking_limit)
    upper=jnp.minimum(2.,previous_acceleration+h)
    # At the exact release boundary, stored float32 speed differences can
    # reverse interval endpoints by a few ulps. Keep the jerk-limited endpoint
    # there, rather than falling back to full braking. This is a floating-point
    # error bound, not an added physical tolerance or a changed safety limit.
    roundoff=8.*jnp.finfo(v.dtype).eps*(1.+v/dt+jnp.abs(previous_acceleration))
    feasible=lower<=upper+roundoff
    fallback=jnp.clip(jnp.clip(desired_acceleration,previous_acceleration-h,previous_acceleration+h),-6.,2.)
    acceleration=jnp.where(feasible,jnp.clip(desired_acceleration,lower,upper),fallback)
    return jnp.maximum(0.,speed+dt*acceleration),feasible
