"""Comparison-only braking measurement from one second of observed positions.

The existing velocity-window eligibility gates remain authoritative. Fit
position = offset + speed*t + acceleration*t²/2 to the same observed window,
subtract two regression standard errors, and cap braking by the velocity
point estimate and the existing 3 m/s² cap. This changes measurement noise,
not the assumption that observed braking continues into the future. It is
not a prediction uncertainty envelope or a guarantee of safe future motion.
"""
import numpy as np
from autonav.environment.five_behavior.prediction_window import observed_rear_braking_window


def observed_rear_position_braking(ego, other, velocities, positions, valid):
    baseline = observed_rear_braking_window(ego, other, velocities, valid)
    if baseline <= 0:
        return 0.
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (11, 2) or not np.isfinite(positions).all():
        return baseline
    direction = other.velocity / other.speed
    time = np.arange(11) * .1
    time -= time.mean()
    design = np.c_[np.ones(11), time, .5*time*time]
    # Subtract the observed current position before fitting large world XY.
    distance = (positions-positions[-1]) @ direction
    coefficients = np.linalg.lstsq(design, distance, rcond=None)[0]
    residual = distance-design @ coefficients
    variance = float(residual @ residual / 8)
    error = np.sqrt(variance * np.linalg.inv(design.T @ design)[2, 2])
    velocity_slope = float(time @ (np.asarray(velocities) @ direction)/(time @ time))
    return float(np.clip(min(-coefficients[2]-2*error, -velocity_slope), 0., 3.))
