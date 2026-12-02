"""Candidate-only linearizations of the existing tangential jerk definition."""
import numpy as np


def tangential_jerk_linearization(vx, ax, jx, vy, ay, jy, matrices):
    """Value and exact derivative with respect to lateral position knots.

    Apply only where speed is nonzero. This is not a safety certificate: the
    nonlinear trajectory and virtual PD still undergo the production checks.
    """
    speed=np.sqrt(vx*vx+vy*vy)
    dot=vx*ax+vy*ay
    numerator=ax*ax+ay*ay+vx*jx+vy*jy
    value=numerator/speed-dot*dot/speed**3
    dv=jy/speed-numerator*vy/speed**3-2*dot*ay/speed**3+3*dot*dot*vy/speed**5
    da=2*ay/speed-2*dot*vy/speed**3
    dj=vy/speed
    m1,m2,m3=matrices
    return value,dv[:,None]*m1+da[:,None]*m2+dj[:,None]*m3
