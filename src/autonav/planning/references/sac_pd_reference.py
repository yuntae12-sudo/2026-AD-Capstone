"""Opt-in PD-aware candidate generation; controller and checker stay unchanged."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from autonav.contracts.planning import Maneuver
from autonav.planning.trajectory import Trajectory
from autonav.scenarios.road_geometry import project, sample, wrap
from autonav.planning.fan.sac_fan_restart import _profile_matrices_for
from autonav.planning.interpolation import current_interpolation, first_knot_velocity_weights
from autonav.planning.references.sac_command_reference import CommandAwareReference
from autonav.planning.references.lateral import spatial_residual
from autonav.planning.references.longitudinal import stop_approach_speed


from autonav.planning.references.longitudinal import _split_bezier


from autonav.planning.references.longitudinal import subdivided_bounds


from autonav.planning.references.longitudinal import _subdivided_bounds_for


from autonav.planning.references.longitudinal import pd_reference_speed


from autonav.planning.references.longitudinal import pd_profile


from autonav.planning.references.lateral import curve_positions


from autonav.planning.references.longitudinal import lateral_entry_speed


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
