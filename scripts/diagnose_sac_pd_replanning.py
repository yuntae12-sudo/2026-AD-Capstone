#!/usr/bin/env python3
"""Synthetic straight-line replanning diagnostic, not WOMD performance."""
from autonav.paths import repository_root
import argparse
import json
from pathlib import Path
import sys
ROOT=repository_root()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a new output path')
    import numpy as np
    from types import SimpleNamespace as NS
    from autonav.contracts.planning import Maneuver
    from autonav.contracts.control import Ego, PDMemory
    from autonav.planning.trajectory import Trajectory
    from autonav.control.pd import pd_control
    from autonav.control.vehicle_model import advance
    from autonav.planning.references.sac_command_reference import _reference
    from autonav.planning.references.sac_pd_reference import pd_profile, pd_reference_speed
    arms=[]
    for method in ('reset_ramp','pd_aware'):
        ego=Ego(np.zeros(2),np.array([10.,0.]),np.zeros(2),True,0.,4.,2.)
        memory=PDMemory();rows=[]
        for tick in range(100):
            if method=='reset_ramp':
                e=NS(ego=ego,route=NS(center=np.array([[0.,0.],[1000.,0.]]),length=1000.,speed_limit=lambda xy:15.),
                     command=NS(draft=NS(maneuver=Maneuver.KEEP,desired_speed_mps=2.)))
                xy=_reference(e)
            else:
                wanted=float(np.clip(.8*(2.-ego.speed),-2.,1.5))
                distance=pd_profile(ego.speed,float(ego.acceleration[0]),2.,pd_reference_speed(ego.speed,wanted,memory),1000.)
                if distance is None:raise RuntimeError('unexpected infeasible synthetic profile')
                xy=ego.position+np.c_[distance,np.zeros(30)]
            tr=Trajectory(NS(generated_tick=tick,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
                anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,xy_world=xy))
            control,memory=pd_control(tr,ego,memory,tick)
            ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
            rows.append(dict(tick=tick,speed_mps=ego.speed,acceleration_mps2=control.acceleration_mps2))
        arms.append(dict(method=method,final_speed_mps=ego.speed,displacement_m=float(ego.position[0]),ticks=rows))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(scope='SYNTHETIC_PD_REPLANNING_NOT_WOMD',initial_speed_mps=10.,target_speed_mps=2.,
        duration_s=10.,controller='unchanged common pd_control',scene_check_executed=False,arms=arms),indent=2))
    print([(arm['method'],arm['final_speed_mps']) for arm in arms])


if __name__=='__main__':main()
