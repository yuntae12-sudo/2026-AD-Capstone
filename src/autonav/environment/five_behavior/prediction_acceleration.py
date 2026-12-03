"""Comparison-only accelerating rear forecast from one second of past velocity.

The positive trend must exceed its regression noise estimate and remain positive
in recent observations. The upper two-standard-error estimate is bounded at
3 m/s²; this is a declared prediction assumption, not a future-motion guarantee.
The original braking estimator is retained separately for decelerating actors.
"""
import numpy as np


def observed_rear_acceleration_window(ego, other, velocities, valid):
    velocities=np.asarray(velocities,dtype=float);valid=np.asarray(valid,dtype=bool)
    if velocities.shape!=(11,2) or valid.shape!=(11,) or not valid.all() or not np.isfinite(velocities).all():
        return 0.
    heading=np.array([np.cos(ego.yaw),np.sin(ego.yaw)])
    if (other.position-ego.position)@heading>=0 or other.speed<.1:return 0.
    direction=other.velocity/other.speed
    if direction@heading<.98:return 0.
    along=velocities@direction;side=velocities@np.array([-direction[1],direction[0]])
    times=np.arange(11)*.1;times-=times.mean();denominator=times@times
    slope=float(times@along/denominator)
    if np.min(along)<0 or abs(times@side/denominator)>.5 or along[-3:].mean()<=along[-6:-3].mean():
        return 0.
    residual=along-(along.mean()+slope*times)
    standard_error=float(np.sqrt((residual@residual/9)/denominator))
    if slope<=2*standard_error:return 0.
    return float(np.clip(slope+2*standard_error,0.,3.))
