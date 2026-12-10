"""Approved comparison: mapped rear continuation and current-state IDM lead.

Geometry is background simulation data, never an ego observation. The original
recorded rear path is retained through its last point, then joined only to the
accepted command's existing, connected, footprint-checked map corridor.
"""
import numpy as np
import jax.numpy as jnp
from scipy.interpolate import CubicHermiteSpline
from waymax import datatypes
from autonav.contracts.planning import DT
from autonav.scenarios.road_geometry import arc, project, sample, wrap
from autonav.environment.five_behavior.rear_physics import bounded_rear_speed


def continued_path(scenario, actor_id, current, route):
    track=next(t for t in scenario.tracks if int(t.id)==actor_id)
    states=[s for s in track.states if s.valid]
    logged=np.array([(s.center_x,s.center_y) for s in states],float).reshape(-1,2)
    if len(logged)<2:raise ValueError('MAPPED_REAR_LOG_GEOMETRY_TOO_SHORT')
    # A fully stationary recording has no tangent to extend. Preserve its log
    # (including validity); do not invent a direction, start or erase this car.
    if (np.all(logged==logged[0]) and current.speed==0.
            and all(s.velocity_x==0. and s.velocity_y==0. for s in states)):
        return None,dict(extension_length_m=0.,path_length_m=0.,
            map_lane_ids=list(route.lane_ids),valid_recorded_states=len(states),
            extension_status='STATIONARY_RECORDED_ACTOR',
            geometry='stationary_log_retained_v1')
    keep=np.r_[True,np.linalg.norm(np.diff(logged,axis=0),axis=1)>1e-4]
    logged=logged[keep]
    if len(logged)<2:raise ValueError('MAPPED_REAR_LOG_GEOMETRY_TOO_SHORT')
    station,_,_=project(logged,current.position)
    logged_s=arc(logged)
    prefix=np.r_[current.position[None],logged[logged_s>station+1e-4]]
    if len(prefix)<2:raise ValueError('MAPPED_REAR_NO_FORWARD_LOG_GEOMETRY')
    last=prefix[-1];s,near,tangent=project(route.center,last)
    def original_only(reason):
        # A missing extension does not invalidate an already recorded path.
        # Keep its finite end; lifecycle audits must still report any actual
        # disappearance. Never invent geometry merely to make a run finish.
        return prefix,dict(log_end_xy=last.tolist(),map_lane_ids=list(route.lane_ids),
            extension_length_m=0.,path_length_m=float(arc(prefix)[-1]),
            extension_status=reason,geometry='original_finite_logged_prefix_only')
    direction=prefix[-1]-prefix[-2];direction/=np.linalg.norm(direction)
    if abs(wrap(np.arctan2(direction[1],direction[0])-np.arctan2(tangent[1],tangent[0])))>np.pi/6:
        return original_only('LOG_END_DIRECTION_DIFFERS_FROM_MAPPED_CORRIDOR')
    end=route.length-current.length/2-.1
    room=end-s
    if room<=current.length:return original_only('LOG_REACHES_KNOWN_MAP_END')
    # Join tangents over four vehicle lengths; validate the actual footprint.
    join=min(4*current.length,room)
    target=sample(route.center,s+join);end_tangent=project(route.center,target)[2]
    spline=CubicHermiteSpline([0.,join],np.array([last,target]),np.array([direction,end_tangent]))
    q=np.linspace(0.,join,max(3,int(np.ceil(join/.25))+1))
    extension=spline(q);derivative=spline(q,1)
    rest=np.arange(s+join+.25,end,.25)
    extension=np.r_[extension,[sample(route.center,x) for x in rest]] if len(rest) else extension
    yaw=np.r_[np.arctan2(derivative[:,1],derivative[:,0]),
              [np.arctan2(*project(route.center,sample(route.center,x))[2][::-1]) for x in rest]]
    if not all(route.contains(p,a,current.length,current.width,.1) for p,a in zip(extension,yaw)):
        return original_only('EXTENSION_REJECTED_FOOTPRINT_OUTSIDE_CORRIDOR')
    path=np.r_[prefix,extension[1:]]
    path=path[np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-5]]
    return path,dict(log_end_xy=last.tolist(),map_lane_ids=list(route.lane_ids),
                     extension_length_m=float(arc(extension)[-1]),path_length_m=float(arc(path)[-1]),
                     join_length_m=float(join),extension_status='CHECKED_CONNECTED_EXTENSION',
                     geometry='logged_prefix_tangent_join_connected_map_v1')


def projection(points, path):
    delta=path[1:]-path[:-1];length=jnp.linalg.norm(delta,axis=-1)
    direction=delta/jnp.maximum(length[:,None],1e-6)
    u=jnp.clip(jnp.sum((points[...,None,:]-path[:-1])*delta,axis=-1)/jnp.maximum(length**2,1e-12),0.,1.)
    closest=path[:-1]+u[...,None]*delta
    index=jnp.argmin(jnp.sum((points[...,None,:]-closest)**2,axis=-1),axis=-1)
    chosen=jnp.take_along_axis(closest,index[...,None,None],axis=-2)[...,0,:]
    tangent=direction[index]
    station=jnp.r_[jnp.zeros(1),jnp.cumsum(length)][index]+jnp.take_along_axis(u,index[...,None],axis=-1)[...,0]*length[index]
    lateral=jnp.sum((points-chosen)*jnp.stack([-tangent[...,1],tangent[...,0]],axis=-1),axis=-1)
    return station,lateral,tangent


class MappedRearIDM:
    """One selected rear; all longitudinal decisions use current traffic only."""
    def __init__(self, actor_id, desired_speed, path, route):
        self.actor_id=actor_id;self.desired_vel=max(.1,desired_speed)
        self.path=jnp.asarray(path,dtype=jnp.float32)
        self.map_center=jnp.asarray(route.center,dtype=jnp.float32)
        self.path_s=jnp.asarray(arc(path),dtype=jnp.float32)
        self.is_controlled_func=lambda state:(state.object_metadata.ids==actor_id)&~state.object_metadata.is_sdc

    def update_trajectory(self,state):
        current=state.current_sim_trajectory
        mask=self.is_controlled_func(state);index=jnp.argmax(mask)
        xy=current.xy[...,0,:];speed=current.speed[...,0]
        s,lateral,tangent=projection(xy,self.map_center)
        yaw=current.yaw[...,0]
        aligned=jnp.cos(yaw)*tangent[:,0]+jnp.sin(yaw)*tangent[:,1]
        side=jnp.sin(yaw)*tangent[:,0]-jnp.cos(yaw)*tangent[:,1]
        half_length=.5*(jnp.abs(aligned)*current.length[...,0]+jnp.abs(side)*current.width[...,0])
        half_width=.5*(jnp.abs(aligned)*current.width[...,0]+jnp.abs(side)*current.length[...,0])
        # Overlapping lateral footprints, current positions/velocities only.
        lead=(current.valid[...,0]&~mask&(s>s[index])&
              (jnp.abs(lateral-lateral[index])<=half_width+half_width[index]))
        gap=jnp.where(lead,s-s[index]-half_length-half_length[index],jnp.inf)
        front=jnp.argmin(gap);distance=jnp.min(gap);v=speed[index]
        lead_speed=jnp.maximum(0.,jnp.sum(current.vel_xy[...,0,:]*tangent,axis=-1)[front])
        desired_gap=2.+jnp.maximum(0.,v*2.+v*(v-lead_speed)/(2*jnp.sqrt(2.*4.)))
        interaction=jnp.where(jnp.isfinite(distance),(desired_gap/jnp.maximum(distance,.01))**2,0.)
        acceleration=2.*(1.-(v/self.desired_vel)**4-interaction)
        previous=datatypes.dynamic_slice(state.sim_trajectory,jnp.maximum(0,state.timestep-1),1,axis=-1)
        old_a=jnp.where(previous.valid[index,0],(v-previous.speed[index,0])/DT,0.)
        # Jerk is relative to actual history, including the log-to-IDM boundary.
        # Clipping this anchor invents a different previous acceleration.
        new_speed,_=bounded_rear_speed(v,old_a,acceleration)
        station,_,_=projection(xy[index],self.path)
        next_s=station+.5*(v+new_speed)*DT
        x=jnp.interp(next_s,self.path_s,self.path[:,0]);y=jnp.interp(next_s,self.path_s,self.path[:,1])
        segment=jnp.clip(jnp.searchsorted(self.path_s,next_s,side='right')-1,0,len(self.path)-2)
        delta=self.path[segment+1]-self.path[segment];heading=jnp.arctan2(delta[1],delta[0])
        valid=current.valid.at[index,0].set(current.valid[index,0]&(next_s<=self.path_s[-1]))
        def put(name,value):
            field=getattr(current,name)
            return field.at[index,0].set(jnp.asarray(value,dtype=field.dtype))
        return datatypes.TrajectoryUpdate(x=put('x',x),y=put('y',y),
            yaw=put('yaw',heading),vel_x=put('vel_x',new_speed*jnp.cos(heading)),
            vel_y=put('vel_y',new_speed*jnp.sin(heading)),valid=valid)

    def select_action(self,params,state,actor_state=None,rng=None):
        from waymax.agents import actor_core
        return actor_core.WaymaxActorOutput(action=self.update_trajectory(state).as_action(),
            actor_state=actor_state,is_controlled=self.is_controlled_func(state))
