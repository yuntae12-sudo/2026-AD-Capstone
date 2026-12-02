"""Experimental braking trend with a noise allowance over 0.5s of past data."""
import numpy as np


def observed_rear_braking_trend(ego, other, velocities, valid):
    velocities=np.asarray(velocities,dtype=float)
    if velocities.shape!=(6,2) or not np.all(valid) or not np.isfinite(velocities).all():
        return 0.
    heading=np.array([np.cos(ego.yaw),np.sin(ego.yaw)])
    if (other.position-ego.position)@heading>=0 or other.speed<.1:
        return 0.
    direction=other.velocity/other.speed
    if direction@heading<.98:
        return 0.
    time=np.arange(6)*.1;centered=time-time.mean();denominator=centered@centered
    along=velocities@direction;side=velocities@np.array([-direction[1],direction[0]])
    slope=float(centered@along/denominator)
    lateral_slope=float(centered@side/denominator)
    if np.min(along)<0 or abs(lateral_slope)>.5 or slope>=-.5:
        return 0.
    residual=along-(along.mean()+slope*centered)
    standard_error=np.sqrt((residual@residual/4)/denominator)
    # More forward travel than the fitted braking trend. This statistical
    # allowance does not guarantee future braking or replace the safety check.
    return float(np.clip(-slope-2*standard_error,0.,3.))
