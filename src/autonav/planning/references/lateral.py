"""Canonical lateral calculations; preserve controller and checker semantics."""

import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.trajectory import Trajectory
from autonav.scenarios.road_geometry import project, sample, wrap
from autonav.planning.references.sac_lateral_profile import _trajectory, bounded_lateral_profile
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile


def command_points(reference, e, distances):
    """Compose launch, STOP alignment and target-lane geometry in execution order."""
    ego = e.ego
    mode = e.command.draft.maneuver
    if ego.speed < 2. and (distances[-1]-distances[-3])/.2 > 2.:
        points, speeds = curve_positions(e, distances, allow_launch_turn=True)
    else:
        points, speeds = curve_positions(e, distances, straight_launch=reference.straight_launch)
        if mode == Maneuver.STOP and .01 <= ego.speed < 2.:
            forward = ego.velocity/ego.speed
            normal = np.array([-forward[1], forward[0]])
            curvature = float(ego.acceleration@normal/ego.speed**2)
            length = max(.4, 8.*abs(curvature)*ego.speed)
            lateral = curvature*length**2*(1-(1+distances/length)*np.exp(-distances/length))
            points = ego.position+distances[:, None]*forward+lateral[:, None]*normal
    if reference.near_end_restart(e):
        shaped = bounded_lateral_profile(e, distances)
        if shaped is not None:
            points = shaped
    reference.alignment_status = 'NOT_REQUIRED'
    if mode == Maneuver.STOP and ego.speed < 2.:
        shaped = reference.align_profile(e, distances)
        reference.alignment_status = 'LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
        if shaped is not None:
            points = shaped
    if reference.continuing(e):
        shaped = pd_corridor_lateral_profile(e, distances,
            extra_times=low_speed_constraint_times(ego, distances), coordinate_jerk_limit=None,
            physical_limits=True)
        reference.alignment_status = 'LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
        if shaped is not None:
            points = shaped
    elif mode == Maneuver.AVOID:
        shaped = pd_corridor_lateral_profile(e, distances,
            extra_times=low_speed_constraint_times(ego, distances), coordinate_jerk_limit=None,
            physical_limits=reference.physical_limits, map_bounded_knots=reference.map_bounded_knots)
        reference.alignment_status = 'LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
        if shaped is not None:
            points = shaped
    if mode == Maneuver.STOP and reference.alignment_status == 'NOT_REQUIRED':
        shaped = reference.align_profile(e, distances)
        reference.alignment_status = 'LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
        if shaped is not None:
            points = shaped
    return points, speeds

def curve_positions(e, distances, *, straight_launch=False, allow_launch_turn=False):
    """Integrate target-lane steering against the bounded longitudinal profile."""
    from types import SimpleNamespace
    ego=e.ego;speed=ego.speed
    heading=float(np.arctan2(ego.velocity[1],ego.velocity[0])) if speed>=.01 else ego.yaw
    forward=np.array([np.cos(heading),np.sin(heading)])
    tr=Trajectory(SimpleNamespace(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
        anchor_velocity_world=np.array([speed,0.]),
        anchor_acceleration_world=np.array([ego.acceleration@forward,0.]),
        xy_world=np.c_[distances,np.zeros(30)]))
    times=np.arange(301)*.01
    longitudinal=tr.evaluate(times)[:,0];velocities=tr.evaluate(times,1)[:,0]
    if (e.command.draft.maneuver==Maneuver.STOP or straight_launch) and speed<2. and not allow_launch_turn:
        # Near rest, steer only after launch: a time-based curvature ramp divided
        # by a tiny velocity creates a large reconstructed curvature derivative.
        return ego.position+distances[:,None]*forward,tr.evaluate(np.arange(1,31)*.1,1)[:,0]
    curvature=float((ego.velocity[0]*ego.acceleration[1]-ego.velocity[1]*ego.acceleration[0])/speed**3) if speed>=.01 else 0.
    xy=ego.position.copy();points=[]
    for i,step in enumerate(np.diff(longitudinal),1):
        s,nearest,tangent=project(e.route.center,xy)
        lateral=abs(float((xy-nearest)@np.array([-tangent[1],tangent[0]])))
        preview=2.-.8*min(lateral/2.,1.)
        target=sample(e.route.center,min(e.route.length,s+max(8.,preview*max(velocities[i],0.))))
        delta=target-xy
        wanted=2*np.sin(wrap(np.arctan2(delta[1],delta[0])-heading))/max(np.linalg.norm(delta),1.)
        # Stop turning before the future speed vanishes. Reconstructing curved
        # XY knots during a near-zero terminal velocity amplifies tiny finite
        # differences into curvature-rate violations. This only shapes the
        # candidate; the full road/heading/physics checks still decide validity.
        q=float(np.clip((velocities[i]-1.)/2.,0.,1.))
        wanted*=q**3*(10-15*q+6*q*q)
        limit=min(.15,2./max(velocities[i]**2,1.))
        wanted=np.clip(wanted,-limit,limit)
        new_k=float(np.clip(wanted,curvature-.0003,curvature+.0003))
        new_heading=heading+(curvature+new_k)*.5*step
        xy+=step*np.array([np.cos((heading+new_heading)*.5),np.sin((heading+new_heading)*.5)])
        heading,curvature=new_heading,new_k
        if i%10==0:points.append(xy.copy())
    return np.array(points),tr.evaluate(np.arange(1,31)*.1,1)[:,0]


def spatial_residual(residual, points, ego):
    """At launch, lateral offsets grow with distance rather than elapsed time.

    This changes the submitted action, not Actor weights or its raw proposal.
    Return to the original residual by 2 m/s, continuously in initial speed.
    """
    forward = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
    normal = np.array([-forward[1], forward[0]])
    distance = np.maximum(0., (points-ego.position)@forward)
    q = np.clip(ego.speed/2., 0., 1.)
    moving = q**3*(10-15*q+6*q*q)
    gain = moving+(1-moving)*(1-np.exp(-distance/max(ego.length,1.)))**3
    return (residual@forward)[:,None]*forward + (gain*(residual@normal))[:,None]*normal


def low_speed_constraint_times(ego,distances):
    forward=(ego.velocity/ego.speed if ego.speed>=.01
             else np.array([np.cos(ego.yaw),np.sin(ego.yaw)]))
    # Nonstationary auxiliary y prevents terminal snapping of the x polynomial.
    # This trajectory is used only to locate constraint times, never for driving.
    base=_trajectory(distances,.01*np.arange(1,31)*.1,
                     [ego.velocity@forward,.01],[ego.acceleration@forward,0.])
    times=[]
    for index,c in enumerate(base.coefficients):
        velocity=c[0,1:]*np.arange(1,6)/.1
        for threshold in (.0095,.01,.0105,.012,.015,.02):
            equation=velocity.copy();equation[0]-=threshold
            for root in np.polynomial.polynomial.polyroots(equation):
                if abs(root.imag)<1e-8 and 0<=root.real<=1:
                    times.extend(np.clip((index+root.real)*.1+np.array([-1e-6,0,1e-6]),0,3))
    return tuple(np.unique(times))
