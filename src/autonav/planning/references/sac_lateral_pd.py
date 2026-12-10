"""Small-angle common-PD response constraints used only to propose candidates."""
from dataclasses import replace
import numpy as np
from shapely.geometry import Polygon
from autonav.contracts.control import Ego, PDMemory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import wrap
from autonav.planning.references.sac_lateral_profile import _trajectory
from autonav.planning.references.sac_lateral_corridor import lateral_section


def pd_lateral_constraints(e,distances,forward,normal,*,physical_limits=False):
    ego=e.ego
    base=_trajectory(distances,np.zeros(30),[ego.velocity@forward,ego.velocity@normal],
                     [ego.acceleration@forward,ego.acceleration@normal])
    bases=[_trajectory(np.arange(1,31)*.1,y,[1.,0.],[0.,0.]) for y in np.eye(30)]
    nominal=_trajectory(distances,np.zeros(30),[ego.speed,0.],[ego.acceleration@forward,0.])
    virtual=Ego(np.zeros(2),np.array([ego.speed,0.]),np.array([ego.acceleration@forward,0.]),True,0.,ego.length,ego.width)
    memory=e.memory
    def constant(value):
        result=np.zeros(31);result[0]=value;return result
    y=constant(0.);theta=constant(wrap(ego.yaw-np.arctan2(forward[1],forward[0])))
    previous=constant(memory.previous_e_y);filtered=constant(memory.filtered_de_y);valid=memory.errors_valid
    area=getattr(e.route,'area',None)
    if area is None:area=Polygon(e.route.polygon)
    rows=[];rhs=[];half=ego.length/2;side=ego.width/2+.16
    for tick in range(30):
        t=min(tick*.1+np.clip(2/max(virtual.speed,1.),.3,1.),3.)
        target_y=np.r_[base.evaluate(t)[1],[b.evaluate(t)[1] for b in bases]]
        tangent=np.r_[base.evaluate(t,1)[1],[b.evaluate(t,1)[1] for b in bases]]/max(base.evaluate(t,1)[0],.05)
        dx=float(base.evaluate(t)[0]-virtual.position[0]);length=max(abs(dx),1.)
        error=target_y-y-theta*dx
        derivative=.5*filtered+5*(error-previous) if valid else constant(0.)
        k=error/length**2+.5*(tangent-theta)/length+.1*derivative/(max(virtual.speed,1.)*length)
        if physical_limits:
            # Existing virtual-PD lateral acceleration limit, with proposal
            # headroom for this small-angle approximation; checker stays 4.
            limit=3.8/max(virtual.speed**2,.01)
            rows.extend([k[1:],-k[1:]])
            rhs.extend([limit-k[0],limit+k[0]])
        # Preserve nominal longitudinal PD memory, including its current errors.
        control,memory=pd_control(nominal,virtual,memory,tick,longitudinal_kp=e.longitudinal_kp)
        step=virtual.speed*.1+.005*control.acceleration_mps2
        y=y+step*theta;theta=theta+step*k
        previous,filtered,valid=error,derivative,True
        virtual=advance(virtual,control.acceleration_mps2,0.)
        for sign in [-1.,1.]:
            section=lateral_section(area,ego.position+(virtual.position[0]+sign*half)*forward,normal)
            if section is None:continue
            lo,hi=section;edge=y+sign*half*theta
            rows.extend([edge[1:],-edge[1:]]);rhs.extend([hi-side-edge[0],edge[0]-lo-side])
    return rows,rhs
