"""Opt-in PD-aware candidate generation; controller and checker stay unchanged."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.control import Trajectory
from autonav.environment.womd_control.geometry import project, sample, wrap
from autonav.planning.fan.sac_fan_restart import _profile_matrices_for
from autonav.environment.womd_control.interpolation import current_interpolation, first_knot_velocity_weights
from autonav.planning.references.sac_command_reference import CommandAwareReference
from autonav.planning.references.sac_command_reference_v3 import spatial_residual, stop_approach_speed


def _split_bezier(points):
    levels=[points]
    while len(levels[-1])>1:
        levels.append((levels[-1][:-1]+levels[-1][1:])*.5)
    return (np.stack([v[0] for v in levels]),
            np.stack([v[-1] for v in levels[::-1]]))


def subdivided_bounds():
    return _subdivided_bounds_for(current_interpolation())


@lru_cache(maxsize=2)
def _subdivided_bounds_for(method):
    """Tighter continuous bounds, not a sparse sampling relaxation.

    Four subintervals per polynomial have the same polynomial as the original
    Bernstein basis. Bounding their control points bounds every time in it.
    """
    original=_profile_matrices_for(method);blocks=[];start=0
    for n in (5,4,3):
        curves=original[start:start+30*n].reshape(30,n,32);start+=30*n
        pieces=[]
        for curve in curves:
            for half in _split_bezier(curve):
                pieces.extend(_split_bezier(half))
        blocks.append(np.concatenate(pieces))
    return np.concatenate(blocks),tuple(len(b) for b in blocks)


def pd_reference_speed(speed, desired_acceleration, memory, *, longitudinal_kp=6.0):
    """Invert the existing unsaturated longitudinal PD equation for one tick."""
    target=float(np.clip(desired_acceleration,memory.last_a-2.,memory.last_a+2.))
    target=float(np.clip(target,max(-6.,-speed/.1),6.))
    if memory.errors_valid:
        error=(target-.05*memory.filtered_de_v+.5*memory.previous_e_v)/(longitudinal_kp+.5)
    else:error=target/longitudinal_kp
    return max(0.,speed+error)


def pd_profile(speed, acceleration, desired, reference_speed, distance_limit, *, jerk_budget=18.5):
    """Prefer the executable first velocity, then the remaining speed profile."""
    m,counts=subdivided_bounds()
    anchor=m[:,:2]@[speed,acceleration];matrix=m[:,2:]
    vmax=max(speed,desired)+.5*max(acceleration,0.)**2+.02
    upper=np.repeat([vmax,max(5.5,acceleration),jerk_budget],counts)
    lower=np.repeat([min(0.,speed),min(-5.5,acceleration),-jerk_budget],counts)
    position=0.;velocity=max(speed,0.);target=[]
    for _ in range(30):
        wanted=min(desired,np.sqrt(4.*max(0.,distance_limit-position)))
        a=np.clip(2.*(wanted-velocity),-3.,1.5)
        v=max(0.,velocity+a*.1);position+=(velocity+v)*.05;velocity=v
        target.append(position)
    # 30 positions, 30 absolute-position errors, one first-velocity error.
    constraints=np.vstack([
        np.c_[matrix,np.zeros((len(matrix),31))],
        np.c_[-matrix,np.zeros((len(matrix),31))],
        np.c_[np.eye(30),-np.eye(30),np.zeros(30)],
        np.c_[-np.eye(30),-np.eye(30),np.zeros(30)]])
    rhs=np.r_[upper-anchor,anchor-lower,target,-np.array(target)]
    first=np.zeros(61);first[:30]=first_knot_velocity_weights();first[-1]=-1.
    second=-first;second[-1]=-1.
    constraints=np.r_[constraints,first[None],second[None]]
    rhs=np.r_[rhs,reference_speed,-reference_speed]
    cost=np.r_[np.zeros(30),np.full(30,.01),100.]
    r=linprog(cost,A_ub=constraints,b_ub=rhs,
              bounds=[(0.,max(0.,distance_limit))]*30+[(0.,None)]*31,method='highs')
    return r.x[:30] if r.success else None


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


def lateral_entry_speed(e, desired):
    """Do not plan to brake into a faster rear vehicle's projected entry.

    This is a candidate speed objective, not an override of the commanded lane
    or any collision check. It uses the current snapshot and CV prediction only.
    """
    ego=e.ego;forward=np.array([np.cos(ego.yaw),np.sin(ego.yaw)])
    normal=np.array([-forward[1],forward[0]])
    ids=[]
    for actor in e._check_objects():
        delta=actor.position-ego.position;behind=float(delta@forward)
        if not -15.<behind<0.:continue
        lateral=delta@normal+np.arange(0.,3.01,.1)*float((actor.velocity-ego.velocity)@normal)
        if np.min(abs(lateral))>(ego.width+actor.width)/2+.3:continue
        actor_speed=float(actor.velocity@forward)
        if actor_speed>desired:
            desired=min(15.,e.route.speed_limit(ego.position),actor_speed+.5)
            ids.append(actor.object_id if hasattr(actor,'object_id') else None)
    return desired,ids


class PDAwareReference(CommandAwareReference):
    extended_commands=False
    straight_launch=False
    proposal_version='pd-aware-reference-experimental-v4'

    def make_points(self,e,distances):
        return curve_positions(e,distances,straight_launch=self.straight_launch)

    def residual_offset(self,e,speeds,residual,forward,normal):
        q=np.clip(speeds/2.,0.,1.);gate=q**3*(10-15*q+6*q*q)
        if e.command.draft.maneuver!=Maneuver.STOP or e.ego.speed>=2.:
            q=np.clip((speeds-1.)/2.,0.,1.);gate=q**3*(10-15*q+6*q*q)
            return gate[:,None]*residual
        return (residual@forward)[:,None]*forward+(gate*(residual@normal))[:,None]*normal

    def desired_speed(self,e,remaining,desired):
        return desired

    def desired_acceleration(self,e,desired):
        return float(np.clip((desired-e.ego.speed)*.8,-2.,1.5))

    def map_end_reserve(self,e):
        return 1.05

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        return pd_profile(speed,acceleration,desired,next_speed,remaining,jerk_budget=budget)

    def center(self,e,token,original):
        mode=e.command.draft.maneuver
        if mode in (Maneuver.MERGE,Maneuver.AVOID):
            self.lateral_recovery_route=(token.episode_uid,e.target_route.route_id)
        continuing=(mode==Maneuver.KEEP and getattr(self,'lateral_recovery_route',None)==
                    (token.episode_uid,e.route.route_id))
        if mode not in (Maneuver.MERGE,Maneuver.AVOID,Maneuver.STOP) and not continuing and not self.extended_commands:
            return super().center(e,token,original)
        ego=e.planning_anchor(token);self.active=True
        heading=float(np.arctan2(ego.velocity[1],ego.velocity[0])) if ego.speed>=.01 else ego.yaw
        forward=np.array([np.cos(heading),np.sin(heading)])
        normal=np.array([-forward[1],forward[0]])
        if ego.speed<.01 and (abs(ego.velocity@normal)>1e-6 or abs(ego.acceleration@normal)>1e-6):
            points=np.repeat(ego.position[None],30,axis=0);status='SETTLING_LATERAL_DRIFT';detail={}
        else:
            s=project(e.route.center,ego.position)[0]
            # The checker allows up to 0.75 m of PD position error, but still
            # checks the virtual vehicle footprint against the finite map.
            # Reserve that tracking envelope in the candidate, not the checker.
            end_reserve=self.map_end_reserve(e)
            remaining=max(0.,e.route.length-s-ego.length/2-end_reserve)
            desired=min(10.,e.route.speed_limit(ego.position),remaining/5.)
            rear_entries=[]
            if mode==Maneuver.STOP:
                remaining=min(remaining,max(0.,project(e.route.center,e.command.draft.target_pose_world[:2])[0]-s-.3))
                desired=min(desired,stop_approach_speed(e))
            else:
                desired=min(desired,e.command.draft.desired_speed_mps)
                if continuing:desired=min(desired,stop_approach_speed(e))
                else:desired,rear_entries=lateral_entry_speed(e,desired)
            desired=self.desired_speed(e,remaining,desired)
            wanted=self.desired_acceleration(e,desired)
            next_speed=pd_reference_speed(ego.speed,wanted,e.memory,
                                          longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
            # Curving the longitudinal profile and reconstructing XY derivatives
            # consumes jerk headroom. The full 2D checker remains authoritative.
            budget=18.5 if mode==Maneuver.STOP and ego.speed<2. else 16.
            distances=self.make_distances(e,ego.speed,float(ego.acceleration@forward),desired,next_speed,remaining,budget)
            detail=dict(desired_speed_mps=desired,desired_acceleration_mps2=wanted,
                        requested_first_reference_speed_mps=next_speed,known_distance_m=remaining,
                        generator_jerk_budget_mps3=budget,rear_entry_speed_objective=bool(rear_entries),
                        finite_map_end_reserve_m=end_reserve,post_lateral_keep_recovery=continuing,
                        longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
            if distances is None:
                return original,dict(source='SAC_MEAN',active=False,error='PD_REFERENCE_INFEASIBLE',**detail)
            points,speeds=self.make_points(e,distances)
            tau=np.arange(1,31)*.1
            anchor=ego.position+tau[:,None]*ego.velocity+.5*tau[:,None]**2*ego.acceleration
            residual=spatial_residual(original.xy_world-anchor,points,ego)
            # A future stop also needs vanishing lateral residual, even after
            # travelling a nonzero distance. No checker tolerance is modified.
            points+=self.residual_offset(e,speeds,residual,forward,normal)
            detail['first_reference_speed_mps']=float(speeds[0])
            status='PD_AWARE_DISTANCE_SHAPED_RESIDUAL'
        p=e.proposal_from_world(points,token,sequence='command-center',model_version=self.proposal_version)
        return p,dict(source='COMMAND_AWARE_REFERENCE',active=True,profile_status=status,
            action_semantics='pd_aware_spatial_residual_v4',rule_assistance=True,
            mode=mode.value,not_a_learned_policy_improvement=True,**detail)
