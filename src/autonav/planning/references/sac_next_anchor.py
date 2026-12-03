"""Candidate-only feasibility of the next straight PD planning anchor.

A valid finite-horizon trajectory can execute one PD step into a state from
which a new nonnegative-speed, jerk-bounded interpolant is infeasible. Couple
one additional longitudinal LP to the current one. Its knots are a feasibility
witness only: the policy still emits 30 points and selects seven candidates.
No guarantee is made for moving bounds, lateral motion or recursive viability;
the unchanged full checker remains authoritative.
"""
import numpy as np
from autonav.planning.references.sac_pd_reference import subdivided_bounds
from autonav.environment.womd_control.interpolation import first_knot_velocity_weights
from autonav.environment.womd_control.control import PDMemory


def augment_static_next_anchor(cost,A,b,bounds,p):
 from autonav.planning.references.sac_pd_reference_v11 import pd_response_matrices
 matrices=pd_response_matrices(p['speed'],p['memory'],longitudinal_kp=p['longitudinal_kp'])
 pos,vel,acc=[m[0] for m in matrices]
 error=np.r_[-p['speed'],first_knot_velocity_weights()]
 derivative=5*error if p['memory'].errors_valid else np.zeros(31)
 if p['memory'].errors_valid:derivative[0]+=.5*p['memory'].filtered_de_v-5*p['memory'].previous_e_v
 n=len(cost);base=np.c_[A,np.zeros((len(A),30))];rhs=list(b);rows=[]
 def add(current,future,limit):
  current=np.atleast_2d(current);future=np.atleast_2d(future)
  row=np.zeros((len(current),n+30));row[:,:30]=current[:,1:];row[:,n:]=future
  rows.extend(row);rhs.extend(np.broadcast_to(limit,(len(current),))-current[:,0])
 matrix,counts=subdivided_bounds();anchor=matrix[:,:2]@np.array([vel,acc]);future=matrix[:,2:]
 vmax=p['velocity_ceiling']
 for c,f,lim in [(anchor,future,np.repeat([vmax,5.5,p['budget']],counts)),(-anchor,-future,np.repeat([0.,5.5,p['budget']],counts))]:add(c,f,lim)
 # PD response is affine in initial velocity and old filtered errors.
 zero=pd_response_matrices(0.,PDMemory(errors_valid=True),longitudinal_kp=p['longitudinal_kp'])
 vs=pd_response_matrices(1.,PDMemory(errors_valid=True),longitudinal_kp=p['longitudinal_kp'])
 es=pd_response_matrices(0.,PDMemory(errors_valid=True,previous_e_v=1.),longitudinal_kp=p['longitudinal_kp'])
 fs=pd_response_matrices(0.,PDMemory(errors_valid=True,filtered_de_v=1.),longitudinal_kp=p['longitudinal_kp'])
 cur=[];fut=[]
 for z,v,e,f in zip(zero,vs,es,fs):
  cur.append(v[:,0,None]*vel+e[:,0,None]*error+f[:,0,None]*derivative)
  fut.append(z[:,1:])
 future_distance=max(0.,p['distance']-_position_reserve.get())
 for i,(lo,hi) in enumerate([(0.,future_distance),(0.,vmax),(-5.5,5.5)]):
  add(cur[i]+(pos if i==0 else 0),fut[i],hi);add(-cur[i],-fut[i],-lo)
 changes=cur[2]-np.vstack([acc,cur[2][:-1]]);df=fut[2]-np.vstack([np.zeros(30),fut[2][:-1]])
 add(changes,df,2.);add(-changes,-df,2.)
 # Future reference knots cannot exceed the remaining static travel.
 add(np.tile(pos,(30,1)),np.eye(30),future_distance)
 return np.r_[cost,np.zeros(30)],np.r_[base,rows],np.array(rhs),bounds+[(0.,None)]*30

from contextlib import contextmanager
from contextvars import ContextVar

_enabled = ContextVar('static_next_anchor_feasibility', default=0)
_position_reserve = ContextVar('next_anchor_position_roundoff', default=0.)
_precise_check = ContextVar('next_anchor_precise_check', default=False)


@contextmanager
def anchor_solver_scope(mode, *, position_reserve_m=None, precise=False):
    """Bounded internal solve: disable recursion or request one coupled witness."""
    token = _enabled.set(mode)
    precision = _precise_check.set(precise)
    reserve = _position_reserve.set(
        _position_reserve.get() if position_reserve_m is None else position_reserve_m)
    try:
        yield
    finally:
        _enabled.reset(token)
        _precise_check.reset(precision)
        _position_reserve.reset(reserve)


def anchor_solver_state():
    return _enabled.get(), _position_reserve.get()

@contextmanager
def next_anchor_scope(*, include_implicit_ceiling=False, position_reserve_m=0.):
    if not np.isfinite(position_reserve_m) or position_reserve_m < 0:
        raise ValueError('next-anchor position reserve must be finite and nonnegative')
    token = _enabled.set(max(_enabled.get(), 2 if include_implicit_ceiling else 1))
    position_token = _position_reserve.set(max(_position_reserve.get(), position_reserve_m))
    try:
        yield
    finally:
        _enabled.reset(token)
        _position_reserve.reset(position_token)

def eligible(minimum, maximum, distance):
    return (_enabled.get()
        and (minimum is None or np.all(np.asarray(minimum) == 0.))
        and (maximum is None or np.all(np.asarray(maximum) == distance)))

def requested_for_ceiling(velocity_ceiling):
    return velocity_ceiling is not None or _enabled.get() == 2

def bounded_solver_options():
    # An 8.6e-8 violation in a next-state witness was accepted by the default
    # LP tolerance, while the independently solved next LP was infeasible.
    return (dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
            if _enabled.get() == 2 or _precise_check.get() else None)

class NextAnchorReference:
    def __init__(self, reference):
        self.reference = reference
    @property
    def active(self):
        return self.reference.active
    def center(self, environment, token, original):
        with next_anchor_scope():
            proposal, detail = self.reference.center(environment, token, original)
        return proposal, dict(detail, next_anchor_model='static_pd_two_step_v1',
                              next_anchor_scope='static_longitudinal_bounds_only')
