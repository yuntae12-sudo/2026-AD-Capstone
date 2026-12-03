"""Opt-in command-aware hybrid reference, not learned SAC or a safety override.

Retains SAC's world-coordinate residual around a bounded bicycle reference.
The seven-candidate selector and full production checker remain authoritative.
"""
from dataclasses import dataclass
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.scenarios.road_geometry import project, sample, wrap


@dataclass
class CommandAwareReference:
    fallback: object
    active: bool = False

    def center(self,e,token,original):
        mode=e.command.draft.maneuver
        if mode not in (Maneuver.MERGE,Maneuver.AVOID,Maneuver.STOP):
            center,detail=self.fallback.center(e,token,original)
            self.active=self.fallback.active
            return center,detail
        ego=e.planning_anchor(token)
        self.active=True
        # Settling a measured almost-stationary lateral drift is a separate,
        # checked candidate. Never substitute a false zero velocity/acceleration.
        if ego.speed<.01 and (np.linalg.norm(ego.velocity)>1e-6 or np.linalg.norm(ego.acceleration)>1e-6):
            points=np.repeat(ego.position[None],30,axis=0)
            status='SETTLING_ACTUAL_DRIFT'
        else:
            points=_reference(e)
            if points is None:
                return original,dict(source='SAC_MEAN',active=False,error='REFERENCE_OUTSIDE_KNOWN_MAP')
            tau=np.arange(1,31)*.1
            anchor=ego.position+tau[:,None]*ego.velocity+.5*tau[:,None]**2*ego.acceleration
            points=points+(original.xy_world-anchor)
            status='BOUNDED_BICYCLE_PLUS_SAC_RESIDUAL'
        proposed=e.proposal_from_world(points,token,sequence='command-center',model_version='command-recovery-experimental-v1')
        return proposed,dict(source='COMMAND_AWARE_REFERENCE',active=True,profile_status=status,
            action_semantics='original_gaussian_residual_about_command_reference_v1',
            rule_assistance=True,mode=mode.value,not_a_learned_policy_improvement=True)


def _reference(e, lookahead_seconds=1.2, minimum_lookahead=6.,
               clamp_preview=False, speed_cap=None):
    ego=e.ego;route=e.route;draft=e.command.draft
    xy=ego.position.copy();speed=ego.speed
    heading=float(np.arctan2(ego.velocity[1],ego.velocity[0])) if speed>=.01 else ego.yaw
    forward=np.array([np.cos(heading),np.sin(heading)])
    accel=float(ego.acceleration@forward)
    curvature=float((ego.velocity[0]*ego.acceleration[1]-ego.velocity[1]*ego.acceleration[0])/(speed**3)) if speed>=.01 else 0.
    dt=.01;points=[]
    stop_s=project(route.center,draft.target_pose_world[:2])[0] if draft.maneuver==Maneuver.STOP else None
    for i in range(300):
        s,_,_=project(route.center,xy)
        lookahead=max(minimum_lookahead,speed*lookahead_seconds)
        if s+lookahead>route.length and not clamp_preview:return None
        target=sample(route.center,min(s+lookahead,route.length))
        delta=target-xy
        desired_kappa=2*np.sin(wrap(np.arctan2(delta[1],delta[0])-heading))/max(np.linalg.norm(delta),1.)
        desired_kappa=float(np.clip(desired_kappa,-min(.15,2/max(speed**2,1)),min(.15,2/max(speed**2,1))))
        new_kappa=float(np.clip(desired_kappa,curvature-.03*dt,curvature+.03*dt))
        desired_speed=min(10.,route.speed_limit(xy))
        if speed_cap is not None:desired_speed=min(desired_speed,speed_cap)
        if stop_s is not None:
            desired_speed=min(desired_speed,np.sqrt(2*1.5*max(0.,stop_s-s-.3)))
        else:desired_speed=min(desired_speed,draft.desired_speed_mps)
        desired_accel=float(np.clip((desired_speed-speed)*.8,-2.,1.5))
        # Finite-difference knot derivatives amplify a changing acceleration at
        # the measured anchor. Leave interpolation headroom; checker limits stay.
        new_accel=float(np.clip(desired_accel,accel-1.5*dt,accel+1.5*dt))
        new_speed=max(0.,speed+.5*(accel+new_accel)*dt)
        distance=.5*(speed+new_speed)*dt
        new_heading=heading+.5*(curvature+new_kappa)*distance
        xy=xy+distance*np.array([np.cos(.5*(heading+new_heading)),np.sin(.5*(heading+new_heading))])
        speed,heading,curvature,accel=new_speed,new_heading,new_kappa,new_accel
        if (i+1)%10==0:points.append(xy.copy())
    return np.array(points)

def command_selector(configuration):
    """Compatibility entry; composition lives with the fan selector."""
    from autonav.planning.fan.configuration import command_selector as build
    return build(configuration)
