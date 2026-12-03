"""Finite-stop candidate objective, never a replacement for full path checks.

A cubic velocity joins the observed velocity/acceleration to rest. Its integral
is a quartic position with the requested stopping distance. The next constant
control acceleration is the mean acceleration over the existing control tick.
No time-to-record-end, future traffic, new gain, or reward enters this objective.
"""
import numpy as np


def finite_stop_acceleration(speed, acceleration, distance, jerk_limit, *,
                             acceleration_limit, dt=.1):
    values = np.array([speed, acceleration, distance, jerk_limit, acceleration_limit, dt])
    if (not np.isfinite(values).all() or speed <= 0. or distance <= 0.
            or min(jerk_limit, acceleration_limit, dt) <= 0.):
        return None, {'status': 'NO_FORWARD_STOP_SEGMENT'}
    # Integral of the endpoint-Hermite velocity is v*T/2 + a*T²/12.
    discriminant = 9*speed**2 + 12*acceleration*distance
    if discriminant < 0.:
        return None, {'status': 'NO_REAL_STOP_DURATION'}
    duration = 12*distance/(3*speed + np.sqrt(discriminant))
    b = -3*speed/duration**2 - 2*acceleration/duration
    c = 2*speed/duration**3 + acceleration/duration**2
    acceleration_times = [0., duration]
    if c != 0.:
        extremum = -b/(3*c)
        if 0. < extremum < duration:
            acceleration_times.append(extremum)
    velocity_times = [0., duration]
    for root in np.roots([3*c, 2*b, acceleration]):
        if abs(root.imag) <= 1e-10 and 0. < root.real < duration:
            velocity_times.append(float(root.real))
    tv = np.array(velocity_times); ta = np.array(acceleration_times)
    minimum_velocity = float(np.min(speed + acceleration*tv + b*tv**2 + c*tv**3))
    peak_acceleration = float(np.max(np.abs(acceleration + 2*b*ta + 3*c*ta**2)))
    peak_jerk = float(max(abs(2*b), abs(2*b + 6*c*duration)))
    detail = dict(duration_s=float(duration), nominal_stop_progress_m=float(distance),
                  minimum_velocity_mps=minimum_velocity,
                  peak_acceleration_mps2=peak_acceleration, peak_jerk_mps3=peak_jerk)
    if (minimum_velocity < -1e-10 or peak_acceleration > acceleration_limit
            or peak_jerk > jerk_limit):
        return None, dict(detail, status='NOMINAL_LIMIT_EXCEEDED')
    t = min(dt, duration)
    next_speed = speed + acceleration*t + b*t*t + c*t**3
    wanted = float((max(0., next_speed)-speed)/dt)
    return wanted, dict(detail, status='FINITE_STOP_OBJECTIVE',
                        desired_tick_acceleration_mps2=wanted)
