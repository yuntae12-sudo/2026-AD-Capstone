"""Opt-in rear braking forecast from observed history, never future states.

This changes the forecast assumption, not the collision margin. It is not an
uncertainty envelope or a guarantee that the observed braking will continue.
"""
import numpy as np


def observed_rear_deceleration(ego, other, velocities, valid):
    velocities = np.asarray(velocities, dtype=float)
    if velocities.shape != (3, 2) or not np.all(valid) or not np.isfinite(velocities).all():
        return 0.
    heading = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
    if float((other.position-ego.position)@heading) >= 0 or other.speed < .1:
        return 0.
    direction = other.velocity/other.speed
    if direction@heading < .98:
        return 0.
    along = velocities@direction
    side = velocities@np.array([-direction[1], direction[0]])
    if np.any(along < 0) or np.max(abs(np.diff(side)))/.1 > .5:
        return 0.
    braking = -np.diff(along)/.1
    if np.min(braking) < .5:
        return 0.
    # Use half the weakest observed braking, capped at 3m/s². Compared with
    # extrapolating measured acceleration, this forecasts more forward travel.
    return float(min(3., .5*np.min(braking)))
