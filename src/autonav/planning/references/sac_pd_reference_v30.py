"""Candidate-only reference/PD STOP bound refinement and interpolation headroom."""
import numpy as np
from autonav.contracts.planning import Maneuver, Source
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import box, project
from autonav.planning.references.sac_pd_reference import pd_profile
from autonav.planning.references.sac_pd_reference_v29 import StableRearStopReference


def reference_stop_excess(e,proposal):
    """Use the command checker's reference footprint, times and heading.

    PD lag can keep the virtual car inside while the proposed reference has
    already crossed the STOP boundary. Refining only the virtual trajectory
    therefore misses a command violation even for a zero-residual reference.
    """
    tr=Trajectory(proposal)
    limit=(project(e.route.center,e.command.draft.target_pose_world[:2])[0]
           +e.ego.length/2+e.settings['stop_position_tolerance_m'])
    times=np.arange(e.tick*.1,tr.end+1e-8,.02)
    corners=np.array([box(p,y,e.ego.length,e.ego.width)
                      for p,y in zip(tr.evaluate(times),tr.yaws(times))])
    front=e.route.project_many(corners.reshape(-1,2))[0]
    return max(0.,float(np.max(front)-limit))


def virtual_stop_excess(e,proposal):
    tr=Trajectory(proposal);ego=e.ego;memory=e.memory
    limit=(project(e.route.center,e.command.draft.target_pose_world[:2])[0]
           +ego.length/2+e.settings['stop_position_tolerance_m'])
    excess=0.
    for tick in range(e.tick,int(round(tr.end/.1))):
        control,memory=pd_control(tr,ego,memory,tick,Source.NEW,longitudinal_kp=e.longitudinal_kp)
        for dt in np.arange(.02,.10001,.02):
            pose=advance(ego,control.acceleration_mps2,control.curvature_per_m,float(dt))
            front=max(e.route.project_many(box(pose.position,pose.yaw,pose.length,pose.width))[0])
            excess=max(excess,float(front-limit))
        ego=advance(ego,control.acceleration_mps2,control.curvature_per_m)
    return excess


class RefinedCandidateReference(StableRearStopReference):
    proposal_version='pd-refined-candidate-experimental-v30'

    def goal_distance(self,e):
        return max(0.,super().goal_distance(e)-getattr(self,'stop_bound_correction',0.))

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver in (Maneuver.MERGE,Maneuver.AVOID):
            return pd_profile(speed,acceleration,desired,next_speed,remaining,jerk_budget=4.)
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        self.stop_bound_correction=0.;refinements=0;bounds=[]
        proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver==Maneuver.STOP and e.stop_reasons=={'traffic'} and not e._map_stops():
            for _ in range(2):
                if detail.get('source')!='COMMAND_AWARE_REFERENCE':break
                reference_excess=reference_stop_excess(e,proposal)
                virtual_excess=virtual_stop_excess(e,proposal)
                bounds.append(dict(reference_excess_m=reference_excess,virtual_excess_m=virtual_excess))
                excess=max(reference_excess,virtual_excess)
                if excess<=1e-6:break
                self.stop_bound_correction+=excess+.003;refinements+=1
                proposal,detail=super().center(e,token,original)
        if e.command.draft.maneuver in (Maneuver.MERGE,Maneuver.AVOID):
            detail['generator_jerk_budget_mps3']=4.
        return proposal,dict(detail,action_semantics='pd_refined_candidate_experimental_v30',
            stop_bound_refinements=refinements,stop_bound_correction_m=self.stop_bound_correction,
            stop_bound_checks=bounds)
