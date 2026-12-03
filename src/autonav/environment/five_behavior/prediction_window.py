"""Comparison-only rear braking estimate over one second of observed history."""
import numpy as np


def observed_rear_braking_window(ego, other, velocities, valid):
    velocities = np.asarray(velocities, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if velocities.shape != (11, 2) or valid.shape != (11,) or not valid.all() or not np.isfinite(velocities).all():
        return 0.
    heading = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
    if (other.position-ego.position)@heading >= 0 or other.speed < .1:
        return 0.
    direction = other.velocity/other.speed
    if direction@heading < .98:
        return 0.
    along = velocities@direction
    side = velocities@np.array([-direction[1], direction[0]])
    time = np.arange(11)*.1
    time -= time.mean()
    denominator = time@time
    slope = float(time@along/denominator)
    # Recent averaged speed must still decrease. A longer fit must not persist
    # braking once the observed vehicle has started accelerating again.
    if (np.min(along) < 0 or abs(time@side/denominator) > .5 or slope >= -.5
            or along[-3:].mean() >= along[-6:-3].mean()):
        return 0.
    residual = along-(along.mean()+slope*time)
    standard_error = np.sqrt((residual@residual/9)/denominator)
    # This allowance is not a guarantee of future braking. Full collision
    # checks remain active and the CV control arm must be retained.
    return float(np.clip(-slope-2*standard_error, 0., 3.))
