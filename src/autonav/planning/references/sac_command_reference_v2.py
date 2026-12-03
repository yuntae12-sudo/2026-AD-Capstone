"""Unadopted, checked reference experiment; no policy or safety-limit changes."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project, sample, wrap
from autonav.planning.references.sac_command_reference import CommandAwareReference
from autonav.planning.fan.sac_fan_restart import _profile_matrices


def longitudinal_profile(speed, acceleration, desired, stop_distance=None, *, velocity_headroom=0.):
    """Optimize positions subject to bounds on the actual quintic interpolant.

    These are candidate-generation constraints, not a substitute for the full
    geometric, command, interaction and virtual-PD checks.
    """
    from scipy.optimize import linprog
    m = _profile_matrices()
    anchor = m[:, :2] @ [speed, acceleration]
    matrix = m[:, 2:]
    upper = np.r_[np.full(150, max(speed, desired)+velocity_headroom),
                  np.full(120, max(5.5, acceleration)), np.full(90, 18.)]
    lower = np.r_[np.full(150, min(0., speed)),
                  np.full(120, min(-5.5, acceleration)), np.full(90, -18.)]
    # Reference targets are only an objective. Bernstein bounds constrain the
    # whole piecewise polynomial, including the measured initial acceleration.
    position = 0.; velocity = max(speed, 0.); target = []
    for _ in range(30):
        wanted = desired
        if stop_distance is not None:
            wanted = min(wanted, np.sqrt(6 * max(0., stop_distance-position)))
        a = np.clip((wanted-velocity)*2., -4.5, 1.5)
        next_v = max(0., velocity+a*.1)
        position += (velocity+next_v)*.05
        velocity = next_v
        target.append(position)
    constraints = np.vstack([np.c_[matrix, np.zeros_like(matrix)],
                             np.c_[-matrix, np.zeros_like(matrix)],
                             np.c_[np.eye(30), -np.eye(30)],
                             np.c_[-np.eye(30), -np.eye(30)]])
    bounds = np.r_[upper-anchor, anchor-lower, target, -np.array(target)]
    cost = np.r_[np.zeros(30), np.linspace(2., 1., 30)]
    limit = None if stop_distance is None else max(0., stop_distance)
    result = linprog(cost, A_ub=constraints, b_ub=bounds,
                     bounds=[(0., limit)]*30+[(0., None)]*30, method='highs')
    return result.x[:30] if result.success else None


class InterpolantCommandReference(CommandAwareReference):
    def center(self, e, token, original):
        mode = e.command.draft.maneuver
        if mode not in (Maneuver.MERGE, Maneuver.AVOID, Maneuver.STOP):
            return super().center(e, token, original)
        ego = e.planning_anchor(token)
        forward = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
        normal = np.array([-forward[1], forward[0]])
        # Settle lateral drift only; longitudinal acceleration must not prevent
        # a legitimate launch. Actual initial vectors remain in the proposal.
        settling = ego.speed < .01 and (
            abs(ego.velocity@normal)>1e-6 or abs(ego.acceleration@normal)>1e-6)
        self.active = True
        if settling:
            points = np.repeat(ego.position[None], 30, axis=0)
            status = 'SETTLING_LATERAL_DRIFT'
        else:
            points = self.reference(e)
            if points is None:
                return original, dict(source='SAC_MEAN', active=False,
                                      error='COMMAND_REFERENCE_INFEASIBLE')
            tau = np.arange(1,31)*.1
            anchor = ego.position+tau[:,None]*ego.velocity+.5*tau[:,None]**2*ego.acceleration
            points += original.xy_world-anchor
            status = 'INTERPOLANT_BOUNDED_PLUS_SAC_RESIDUAL'
        proposal = e.proposal_from_world(points, token, sequence='command-center',
                                        model_version='command-recovery-experimental-v2')
        return proposal, dict(source='COMMAND_AWARE_REFERENCE', active=True,
            profile_status=status, action_semantics='original_gaussian_residual_about_command_reference_v2',
            rule_assistance=True, mode=mode.value, not_a_learned_policy_improvement=True)

    @staticmethod
    def reference(e):
        ego, route, draft = e.ego, e.route, e.command.draft
        heading = float(np.arctan2(*ego.velocity[::-1])) if ego.speed>=.01 else ego.yaw
        forward = np.array([np.cos(heading), np.sin(heading)])
        s = project(route.center, ego.position)[0]
        stop_distance = None
        if draft.maneuver == Maneuver.STOP:
            stop_distance = project(route.center, draft.target_pose_world[:2])[0]-s-.3
        desired = min(10., route.speed_limit(ego.position))
        if stop_distance is None:
            desired = min(desired, draft.desired_speed_mps)
        distances = longitudinal_profile(float(ego.velocity@forward),
            float(ego.acceleration@forward), desired, stop_distance)
        if distances is None:
            return None
        xy = ego.position.copy(); points = []; previous = 0.
        curvature = float(np.cross(ego.velocity, ego.acceleration)/ego.speed**3) if ego.speed>=.01 else 0.
        # A longer preview limits lateral overshoot and heading at lane entry.
        for distance in distances:
            step = distance-previous
            speed = max(ego.speed, step/.1)
            lookahead = max(8., speed*2.)
            s = project(route.center, xy)[0]
            if s+lookahead > route.length:
                return None
            delta = sample(route.center, s+lookahead)-xy
            wanted = 2*np.sin(wrap(np.arctan2(delta[1],delta[0])-heading))/max(np.linalg.norm(delta),1.)
            wanted = np.clip(wanted, -min(.15,2/max(speed**2,1)), min(.15,2/max(speed**2,1)))
            new_k = float(np.clip(wanted, curvature-.003, curvature+.003))
            new_heading = heading+(curvature+new_k)*.5*step
            xy += step*np.array([np.cos((heading+new_heading)*.5),np.sin((heading+new_heading)*.5)])
            points.append(xy.copy())
            heading, curvature, previous = new_heading, new_k, distance
        return np.array(points)
