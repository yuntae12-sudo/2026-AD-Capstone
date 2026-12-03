"""Candidate-only linearized footprint bounds from the actual mapped polygon."""
import numpy as np
from shapely.geometry import LineString,Polygon


def lateral_section(area, point, normal):
    section=area.intersection(LineString([point-20.*normal,point+20.*normal]))
    if section.is_empty:return None
    lines=[section] if section.geom_type=='LineString' else list(getattr(section,'geoms',()))
    intervals=[]
    for line in lines:
        if line.geom_type!='LineString':continue
        values=(np.asarray(line.coords)-point)@normal
        intervals.append((float(min(values)),float(max(values))))
    if not intervals:return None
    # Do not bridge disjoint mapped components. Prefer the interval nearest the
    # actual forward line; the full checker still checks all swept footprints.
    return min(intervals,key=lambda b:max(b[0],0.,-b[1]))


def corridor_constraints(e,distances,times,matrices,base,forward,normal,*,moving_threshold=.05):
    from autonav.planning.references.sac_lateral_profile import _trajectory
    # Position matrix uses the same actual C2 interpolant as derivative matrices.
    position=[]
    for basis in np.eye(30):
        position.append(_trajectory(np.arange(1,31)*.1,basis,[1.,0.],[0.,0.]).evaluate(times)[:,1])
    position=np.asarray(position).T
    velocity=base.evaluate(times,1)[:,0]
    constants=base.evaluate(times)[:,1];dy=base.evaluate(times,1)[:,1]
    x=base.evaluate(times)[:,0]
    area=getattr(e.route,'area',None)
    if area is None:area=Polygon(e.route.polygon)
    rows=[];rhs=[];half=e.ego.length/2;side=e.ego.width/2+.13
    # Sampling is a generator approximation; it is not a replacement for the
    # original continuous/swept production road and PD checks.
    indices=np.unique(np.r_[np.arange(0,len(times),25),len(times)-1])
    for i in indices:
        if velocity[i]<moving_threshold:continue
        for sign in [-1.,1.]:
            point=e.ego.position+(x[i]+sign*half)*forward
            section=lateral_section(area,point,normal)
            if section is None:continue
            lo,hi=section
            row=position[i]+sign*half/max(velocity[i],moving_threshold)*matrices[0][i]
            constant=constants[i]+sign*half/max(velocity[i],moving_threshold)*dy[i]
            rows.extend([row,-row]);rhs.extend([hi-side-constant,constant-lo-side])
    return rows,rhs
