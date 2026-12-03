"""Explicit low-speed residual shaping experiment, never a safety exemption."""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_command_reference import CommandAwareReference, _reference
from autonav.planning.references.sac_command_reference_v2 import longitudinal_profile


def stop_approach_speed(e):
    """A stop-line approach must also yield to an intervening lead vehicle.

    This only proposes a speed. All actors and the stop line remain checked by
    the existing checker, including actors outside this same-corridor filter.
    """
    ego=e.ego
    s,projection,tangent=project(e.route.center,ego.position)
    normal=np.array([-tangent[1],tangent[0]])
    lateral=float((ego.position-projection)@normal)
    desired=min(10.,e.route.speed_limit(ego.position))
    for actor in e._check_objects():
        other_s,other_projection,other_tangent=project(e.route.center,actor.position)
        other_lateral=float((actor.position-other_projection)@np.array([-other_tangent[1],other_tangent[0]]))
        if other_s<=s or abs(other_lateral-lateral)>(ego.width+actor.width)/2+.3:
            continue
        gap=other_s-s-(ego.length+actor.length)/2
        desired=min(desired,max(0.,float(actor.velocity@tangent)+.5*(gap-3.-1.5*ego.speed)))
    return desired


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


class SpatialCommandReference(CommandAwareReference):
    def center(self, e, token, original):
        mode = e.command.draft.maneuver
        if mode not in (Maneuver.MERGE, Maneuver.AVOID, Maneuver.STOP):
            return super().center(e, token, original)
        ego = e.planning_anchor(token)
        forward = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
        normal = np.array([-forward[1], forward[0]])
        settling = ego.speed < .01 and (
            abs(ego.velocity@normal)>1e-6 or abs(ego.acceleration@normal)>1e-6)
        self.active = True
        if settling:
            points = np.repeat(ego.position[None], 30, axis=0)
            status = 'SETTLING_LATERAL_DRIFT'
        else:
            # Keep the whole future vehicle within the known finite corridor.
            # This is an early speed target, not map extrapolation or truncation.
            s=project(e.route.center,ego.position)[0]
            remaining=max(0.,e.route.length-s-ego.length/2-.3)
            cap=min(10.,remaining/5.)
            if mode==Maneuver.STOP:cap=min(cap,stop_approach_speed(e))
            if mode == Maneuver.STOP and ego.speed < 2.:
                s = project(e.route.center, ego.position)[0]
                distance = project(e.route.center,e.command.draft.target_pose_world[:2])[0]-s-.3
                initial_a=float(ego.acceleration@forward)
                # Positive measured acceleration cannot instantaneously turn
                # negative. A hard speed ceiling at v0 makes the LP infeasible.
                # Reserve the overshoot for a 1 m/s^3 ramp plus numerical room;
                # the full production speed/acceleration checks still apply.
                headroom=.5*max(initial_a,0.)**2+.01
                profile = longitudinal_profile(float(ego.velocity@forward),initial_a,
                    cap,distance,velocity_headroom=headroom)
                points = None if profile is None else ego.position+profile[:,None]*forward
            else:
                points = _reference(e,lookahead_seconds=2.,minimum_lookahead=8.,
                                    clamp_preview=True,speed_cap=cap)
            if points is None:
                return original,dict(source='SAC_MEAN',active=False,error='COMMAND_REFERENCE_INFEASIBLE')
            tau = np.arange(1,31)*.1
            anchor = ego.position+tau[:,None]*ego.velocity+.5*tau[:,None]**2*ego.acceleration
            points += spatial_residual(original.xy_world-anchor,points,ego)
            status = 'DISTANCE_SHAPED_LAUNCH_RESIDUAL'
        proposal = e.proposal_from_world(points,token,sequence='command-center',
            model_version='command-recovery-experimental-v3')
        return proposal,dict(source='COMMAND_AWARE_REFERENCE',active=True,profile_status=status,
            action_semantics='distance_shaped_lateral_residual_v3',rule_assistance=True,
            residual_shaped=not settling,mode=mode.value,not_a_learned_policy_improvement=True)
