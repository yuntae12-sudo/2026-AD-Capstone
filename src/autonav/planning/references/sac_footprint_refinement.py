"""Opt-in nonlinear footprint refinement under the original full checker.

Migrated from the preserved failure diagnostic. This changes candidate knots,
never the safety checker, physical limits, policy weights or measured anchor.
"""
from dataclasses import replace,asdict
from contextlib import nullcontext,contextmanager
from contextvars import ContextVar
import numpy as np
from scipy.optimize import linprog
from shapely.geometry import Point
from shapely.ops import nearest_points
from autonav.planning.trajectory import Trajectory
from autonav.planning.interpolation import interpolation_scope,current_interpolation
from autonav.planning.references.sac_linear_model import linear_candidate_scope,raw_candidate_model,candidate_stationary_suffix
from autonav.planning.references.sac_lateral_profile import _trajectory
from autonav.contracts.planning import encode_waypoints,WaypointProposal,future_times

_trial=ContextVar('lateral_footprint_trial',default=None)

@contextmanager
def footprint_refinement_trial(enabled=False):
 audit=[]
 token=_trial.set(audit if enabled else None)
 try:yield audit
 finally:_trial.reset(token)

def enabled_for(environment):
 from autonav.contracts.planning import Maneuver
 return _trial.get() is not None and environment.command.draft.maneuver==Maneuver.AVOID

def record(environment,history,accepted,relaxed):
 audit=_trial.get()
 if audit is not None and (relaxed or len(history)>1 or not accepted):
  audit.append(dict(scene_id=environment.token.scene_id,tick=environment.tick,
      accepted=accepted,relaxed_moving_heading_heuristic=relaxed,history=history))

def refine(e,distances,forward,normal,c,A,b,bounds):
 dense=pd_refine=bulk=True
 route=e.route
 points=e.ego.position+distances[:,None]*forward
 proposal=WaypointProposal(e.token,e.command.command_id,f"refinement:{e.tick}",e.tick,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration,e.ego.acceleration_valid,future_times(e.tick),points,encode_waypoints(points,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
 state=dict(proposal=proposal,objects=e._check_objects())
 d=dict(forward=forward,normal=normal,A=A,b=b,bounds=np.array(bounds,dtype=float),distances=distances,c=c,interpolation=current_interpolation(),raw_model=raw_candidate_model(),stationary_suffix=candidate_stationary_suffix())
 f=d['forward'];normal=d['normal'];a=d['A'].copy();b=d['b'].copy()
 bounds=[(None if np.isnan(x) else x,None if np.isnan(y) else y) for x,y in d['bounds']]
 times=np.linspace(0,3.,1501 if dense else 121)
 with interpolation_scope(str(d['interpolation'])),linear_candidate_scope(d['stationary_suffix']) if bool(d['raw_model']) else nullcontext():
  base=_trajectory(d['distances'],np.zeros(30),[e.ego.velocity@f,e.ego.velocity@normal],[e.ego.acceleration@f,e.ego.acceleration@normal])
  bs=[_trajectory(np.arange(1,31)*.1,y,[1.,0.],[0.,0.]) for y in np.eye(30)]
  pm=np.array([tr.evaluate(times)[:,1] for tr in bs]).T;vm=np.array([tr.evaluate(times,1)[:,1] for tr in bs]).T
  bp=base.evaluate(times);bv=base.evaluate(times,1)
 history=[]
 for iteration in range(24 if pd_refine else (12 if dense else 8)):
  solve=linprog(d['c'],A_ub=a,b_ub=b,bounds=bounds,method='highs')
  if not solve.success:history.append(dict(iteration=iteration,solved=False,status=solve.status));break
  y=solve.x[:30];xy=e.ego.position+d['distances'][:,None]*f+y[:,None]*normal
  proposal=replace(state['proposal'],xy_world=xy,raw_u=encode_waypoints(xy,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
  tr=Trajectory(proposal,interpolation_method=e.interpolation_method);check=e._check(tr,state['objects'])
  info=dict(iteration=iteration,solved=True,check=asdict(check));history.append(info)
  if check.valid:return xy,history
  if check.reason=='KINEMATIC_LIMIT' and dense and check.first_failure['constraint']=='tangential_jerk':
   when=check.first_failure['trajectory_time_s']
   def jerk_at(lateral):
    points=e.ego.position+d['distances'][:,None]*f+lateral[:,None]*normal
    prop=replace(state['proposal'],xy_world=points,raw_u=encode_waypoints(points,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
    path=Trajectory(prop,interpolation_method=e.interpolation_method)
    vel,acc,jerk=[path.evaluate(when,k) for k in (1,2,3)];speed=np.linalg.norm(vel)
    return (acc@acc+vel@jerk)/speed-(vel@acc)**2/speed**3
   value=jerk_at(y);sgn=np.sign(value);eps=1e-4
   gradient=np.array([(jerk_at(y+eps*unit)-jerk_at(y-eps*unit))/(2*eps) for unit in np.eye(30)])*sgn
   a=np.vstack([a,np.r_[gradient,np.zeros(30)]]);b=np.r_[b,20.-1e-4-abs(value)+gradient@y]
   info['added_jerk_cut']=True;continue
  if check.reason!='PREDICTED_OFFROAD':break
  cuts=[];limits=[]
  positions=e.ego.position+bp[:,0,None]*f+(bp[:,1]+pm@y)[:,None]*normal
  velocity=bv[:,0,None]*f+(bv[:,1]+vm@y)[:,None]*normal
  for i,(pos,v) in enumerate(zip(positions,velocity)):
   speed=np.linalg.norm(v)
   if speed<.01:continue
   h=v/speed;left=np.array([-h[1],h[0]]);dyaw=bv[i,0]/(speed*speed)*vm[i]
   for front in [-1,1]:
    for side in [-1,1]:
     offset=front*(e.ego.length/2+.1)*h+side*(e.ego.width/2+.1)*left;corner=pos+offset;point=Point(corner)
     if route.area.covers(point):continue
     nearest=np.asarray(nearest_points(route.area.boundary,point)[0].coords[0]);gap=nearest-corner;dist=np.linalg.norm(gap)
     if dist<1e-10:continue
     inward=gap/dist;rot=np.array([-offset[1],offset[0]])
     jac=normal[:,None]*pm[i]+rot[:,None]*dyaw
     row=inward@jac;cuts.append(np.r_[-row,np.zeros(30)]);limits.append(float(inward@(corner-nearest)-row@y-(1e-5 if dense else 0.)))
  if not cuts and pd_refine and check.max_position_error_m > 0:
   from autonav.control.pd import pd_control
   from autonav.control.vehicle_model import advance
   from autonav.scenarios.road_geometry import box
   when=check.first_failure['trajectory_time_s']
   def virtual_corners(lateral):
    points=e.ego.position+d['distances'][:,None]*f+lateral[:,None]*normal
    prop=replace(state['proposal'],xy_world=points,raw_u=encode_waypoints(points,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
    path=Trajectory(prop,interpolation_method=e.interpolation_method)
    pose=e.ego;memory=e.memory;elapsed=when-e.tick*.1;steps=int(np.floor((elapsed+1e-10)/.1))
    for step in range(steps):
     control,memory=pd_control(path,pose,memory,e.tick+step,longitudinal_kp=e.longitudinal_kp)
     pose=advance(pose,control.acceleration_mps2,control.curvature_per_m)
    fraction=elapsed-steps*.1
    if fraction>1e-9:
     control,memory=pd_control(path,pose,memory,e.tick+steps,longitudinal_kp=e.longitudinal_kp)
     pose=advance(pose,control.acceleration_mps2,control.curvature_per_m,fraction)
    return box(pose.position,pose.yaw,pose.length,pose.width,.1),pose.position
   corners,position=virtual_corners(y)
   info['virtual_position_replay_error_m']=float(np.linalg.norm(position-check.first_failure['position_world_xy_m']))
   assert info['virtual_position_replay_error_m']<1e-6
   if bulk:
    def virtual_sweep(lateral):
     points=e.ego.position+d['distances'][:,None]*f+lateral[:,None]*normal
     prop=replace(state['proposal'],xy_world=points,raw_u=encode_waypoints(points,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
     path=Trajectory(prop,interpolation_method=e.interpolation_method)
     pose=e.ego;memory=e.memory;boxes=[]
     for step in range(30):
      control,memory=pd_control(path,pose,memory,e.tick+step,longitudinal_kp=e.longitudinal_kp)
      for duration in np.arange(1,11)*.01:
       sub=advance(pose,control.acceleration_mps2,control.curvature_per_m,float(duration))
       boxes.extend(box(sub.position,sub.yaw,sub.length,sub.width,.1))
      pose=advance(pose,control.acceleration_mps2,control.curvature_per_m)
     return np.asarray(boxes),pose.position
    virtual_corners=virtual_sweep
    corners,_=virtual_corners(y)
   eps=1e-4
   jacobians=np.stack([(virtual_corners(y+eps*unit)[0]-virtual_corners(y-eps*unit)[0])/(2*eps) for unit in np.eye(30)],axis=-1)
   for corner,jac in zip(corners,jacobians):
    point=Point(corner)
    if route.area.covers(point):continue
    nearest=np.asarray(nearest_points(route.area.boundary,point)[0].coords[0]);gap=nearest-corner;dist=np.linalg.norm(gap)
    if dist<1e-10:continue
    inward=gap/dist;row=inward@jac
    cuts.append(np.r_[-row,np.zeros(30)]);limits.append(float(inward@(corner-nearest)-row@y-1e-5))
   info['added_virtual_pd_cuts']=len(cuts)
  info['added_cuts']=len(cuts)
  if not cuts:break
  a=np.vstack([a,cuts]);b=np.r_[b,limits]

 return None,history
