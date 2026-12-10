"""Comparison-only rear velocity fit from eleven observed positions.

Current pose stays observed. Fit a linear XY trend over the previous1s;
do not extrapolate a future record or modify physical actor motion. This
is not an uncertainty envelope and can lag accelerating or turning traffic.
"""
import numpy as np


def observed_rear_position_velocity(ego,other,positions,valid):
    positions=np.asarray(positions,dtype=float);valid=np.asarray(valid,dtype=bool)
    forward=np.array([np.cos(ego.yaw),np.sin(ego.yaw)])
    if (float((other.position-ego.position)@forward)>=0.
            or positions.shape!=(11,2) or valid.shape!=(11,)
            or not valid.all() or not np.isfinite(positions).all()
            or not np.array_equal(positions[-1],other.position)):
        return other.velocity
    time=(np.arange(11)-5)*.1
    return time@(positions-positions[-1])/(time@time)
