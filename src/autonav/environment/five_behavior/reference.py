"""Deterministic integration input, NEVER teacher replay for SAC training."""
import numpy as np
from autonav.contracts.planning import Maneuver, DT, ContractError
from autonav.environment.womd_control.geometry import project, sample


def _motion_reference(e, token):
    """A gradual development input, still emitted as exactly 30 points over 3s.

    The shared interpolator reconstructs derivatives from sampled positions. Its
    piecewise jerk can exceed that of the source quintic. Speed/lateral transitions
    therefore use an 8s polynomial instead of forcing the target within 3s/5s.
    This is not a learned planner or a guarantee of acceptance in arbitrary scenes;
    the unchanged common checker and PD must accept the resulting proposal.
    """
    ego = e.planning_anchor(token)
    start = project(e.route.center, ego.position)[0]
    desired = min(e.command.draft.desired_speed_mps, e.route.speed_limit(ego.position), 15.)
    draft = e.command.draft
    if draft.maneuver == Maneuver.FOLLOW and e.target_cache is not None:
        target = e.target_cache
        position = target.position + target.velocity * (e.tick-e.target_last_tick) * DT
        gap = project(e.route.center, position)[0]-start-(ego.length+target.length)/2
        desired = max(0., min(desired, target.speed + .5 * (
            gap-draft.minimum_gap_m-draft.time_gap_s*ego.speed)))
    duration = 8.
    end = start + .5*(ego.speed+desired)*duration
    if end > e.route.length:
        raise ContractError('development reference exceeds route coverage')
    position = sample(e.route.center, end)
    tangent = project(e.route.center, position)[2]
    coefficients = np.zeros((2, 6))
    coefficients[:, 1] = ego.velocity*duration
    coefficients[:, 2] = ego.acceleration*duration**2/2
    rhs = np.stack([
        position-ego.position-coefficients[:, 1]-coefficients[:, 2],
        desired*tangent*duration-coefficients[:, 1]-2*coefficients[:, 2],
        -2*coefficients[:, 2],
    ], axis=-1)
    matrix = np.array([[1., 1., 1.], [3., 4., 5.], [6., 12., 20.]])
    coefficients[:, 3:] = np.linalg.solve(matrix, rhs.T).T
    z = np.arange(1, 31)*DT/duration
    points = ego.position + np.sum(
        coefficients[None, :, :]*z[:, None, None]**np.arange(6), axis=-1)
    return e.proposal_from_world(points, token, model_version='five-mode-motion-development-v2')


def reference_proposal(e,token):
    if e.command.draft.maneuver != Maneuver.STOP:
        return _motion_reference(e,token)
    ego=e.planning_anchor(token)
    start=project(e.route.center,ego.position)[0]
    goal=project(e.route.center,e.command.draft.target_pose_world[:2])[0]
    speed=ego.speed
    a=float(np.dot(ego.acceleration,project(e.route.center,ego.position)[2]))
    s=start;positions=[]
    for _ in range(30):
        distance=max(goal-s,0.)
        desired=-min(e.settings['stop_comfort_decel_mps2'],speed**2/max(2*distance,0.01))
        # Match original generator's interpolation headroom, not a new checker limit.
        a=float(np.clip(desired,a-.15,a+.15))
        a=max(a,-speed/DT)
        s+=max(0.,speed*DT+.5*a*DT**2)
        speed=max(0.,speed+a*DT)
        positions.append(sample(e.route.center,s))
    return e.proposal_from_world(np.array(positions),token,model_version='five-mode-integration-reference')
