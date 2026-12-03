"""Opt-in command-aware hybrid reference, not learned SAC or a safety override.

Retains SAC's world-coordinate residual around a bounded bicycle reference.
The seven-candidate selector and full production checker remain authoritative.
"""
from dataclasses import dataclass
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project, sample, wrap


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
    from autonav.planning.fan.sac_fan_selector import HybridFanSelector
    selector=HybridFanSelector(configuration)
    keep_bounds=configuration.get('keep_progress_bounds')
    if keep_bounds is not None and (keep_bounds!='checker_forecast_v1'
            or configuration.get('command_reference')!='pd_map_bounded_avoid_v1'):
        raise ValueError('unsupported KEEP forecast generation trial')
    if configuration.get('avoid_residual_safety') and configuration.get('avoid_residual_kinematics'):
        raise ValueError('AVOID full safety replaces, rather than stacks with, kinematic residual projection')
    if configuration.get('command_reference')=='pd_map_bounded_avoid_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import MapBoundedAvoidReference
        if selector.restart is None:raise ValueError('command reference requires restart fallback')
        if keep_bounds:
            from autonav.planning.references.sac_keep_forecast_reference import KeepForecastReference
            selector.restart=KeepForecastReference(selector.restart)
        else:
            selector.restart=MapBoundedAvoidReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_rest_objective_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import StopRestObjectiveReference
        if selector.restart is None:raise ValueError('command reference requires restart fallback')
        selector.restart=StopRestObjectiveReference(selector.restart)
    elif configuration.get('command_reference')=='pd_one_step_static_feasibility_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import OneStepFeasibleReference
        if selector.restart is None:raise ValueError('command reference requires restart fallback')
        selector.restart=OneStepFeasibleReference(selector.restart)
    elif configuration.get('command_reference')=='pd_predictive_stop_geometry_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import PredictiveStopGeometryReference
        if selector.restart is None:raise ValueError('command reference requires restart fallback')
        selector.restart=PredictiveStopGeometryReference(selector.restart)
    elif configuration.get('command_reference')=='pd_aligned_linear_model_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import AlignedLinearReference
        if selector.restart is None:raise ValueError('command reference requires restart fallback')
        selector.restart=AlignedLinearReference(selector.restart)
    elif configuration.get('command_reference')=='pd_consistent_linear_model_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import ConsistentLinearReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ConsistentLinearReference(selector.restart)
    elif configuration.get('command_reference')=='pd_continued_lateral_physical_v3':
        from autonav.planning.references.sac_predictive_avoid_reference import ContinuedPhysicalReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ContinuedPhysicalReference(selector.restart)
    elif configuration.get('command_reference')=='pd_time_indexed_avoid_physical_v2':
        from autonav.planning.references.sac_predictive_avoid_reference import PhysicalPredictiveAvoidReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PhysicalPredictiveAvoidReference(selector.restart)
    elif configuration.get('command_reference')=='pd_time_indexed_avoid_v1':
        from autonav.planning.references.sac_predictive_avoid_reference import PredictiveAvoidReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PredictiveAvoidReference(selector.restart)
    elif configuration.get('command_reference')=='pd_avoid_braking_v37':
        from autonav.planning.references.sac_pd_reference_v37 import AvoidBrakingReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=AvoidBrakingReference(selector.restart)
    elif configuration.get('command_reference')=='pd_traffic_aware_avoid_v36':
        from autonav.planning.references.sac_pd_reference_v36 import TrafficAwareAvoidReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=TrafficAwareAvoidReference(selector.restart)
    elif configuration.get('command_reference')=='pd_avoid_entry_v35':
        from autonav.planning.references.sac_pd_reference_v35 import PDEntryReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PDEntryReference(selector.restart)
    elif configuration.get('command_reference')=='pd_avoid_entry_v34':
        from autonav.planning.references.sac_pd_reference_v34 import AvoidEntryReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=AvoidEntryReference(selector.restart)
    elif configuration.get('command_reference')=='pd_replanned_lateral_v33':
        from autonav.planning.references.sac_pd_reference_v33 import CorridorLateralReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=CorridorLateralReference(selector.restart)
    elif configuration.get('command_reference')=='pd_replanned_lateral_v32':
        from autonav.planning.references.sac_pd_reference_v32 import ManeuverLateralReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ManeuverLateralReference(selector.restart)
    elif configuration.get('command_reference')=='pd_replanned_lateral_v31':
        from autonav.planning.references.sac_pd_reference_v31 import ReplannedLateralReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ReplannedLateralReference(selector.restart)
    elif configuration.get('command_reference')=='bounded_bicycle_residual_v1':
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=CommandAwareReference(selector.restart)
    elif configuration.get('command_reference')=='interpolant_bounded_residual_v2':
        from autonav.planning.references.sac_command_reference_v2 import InterpolantCommandReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=InterpolantCommandReference(selector.restart)
    elif configuration.get('command_reference')=='spatial_launch_residual_v3':
        from autonav.planning.references.sac_command_reference_v3 import SpatialCommandReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=SpatialCommandReference(selector.restart)
    elif configuration.get('command_reference')=='pd_aware_spatial_residual_v4':
        from autonav.planning.references.sac_pd_reference import PDAwareReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PDAwareReference(selector.restart)
    elif configuration.get('command_reference')=='pd_goal_aware_reference_v5':
        from autonav.planning.references.sac_pd_reference_v5 import GoalAwareReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=GoalAwareReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_arrival_reference_v6':
        from autonav.planning.references.sac_pd_reference_v6 import StopArrivalReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopArrivalReference(selector.restart)
    elif configuration.get('command_reference')=='pd_horizon_residual_reference_v7':
        from autonav.planning.references.sac_pd_reference_v7 import HorizonResidualReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=HorizonResidualReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_approach_reference_v8':
        from autonav.planning.references.sac_pd_reference_v8 import StopApproachReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopApproachReference(selector.restart)
    elif configuration.get('command_reference')=='pd_early_stop_reference_v9':
        from autonav.planning.references.sac_pd_reference_v9 import EarlyStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=EarlyStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_map_end_restart_reference_v10':
        from autonav.planning.references.sac_pd_reference_v10 import MapEndRestartReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=MapEndRestartReference(selector.restart)
    elif configuration.get('command_reference')=='pd_bounded_map_end_restart_v11':
        from autonav.planning.references.sac_pd_reference_v11 import PDMapEndRestartReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PDMapEndRestartReference(selector.restart)
    elif configuration.get('command_reference')=='pd_bounded_stop_approach_v12':
        from autonav.planning.references.sac_pd_reference_v12 import PDStopApproachReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=PDStopApproachReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_jerk_headroom_v13':
        from autonav.planning.references.sac_pd_reference_v13 import StopJerkHeadroomReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopJerkHeadroomReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_settling_v14':
        from autonav.planning.references.sac_pd_reference_v14 import StopSettlingReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopSettlingReference(selector.restart)
    elif configuration.get('command_reference')=='pd_conservative_stop_settling_v15':
        from autonav.planning.references.sac_pd_reference_v15 import ConservativeStopSettlingReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ConservativeStopSettlingReference(selector.restart)
    elif configuration.get('command_reference')=='pd_follow_response_v16':
        from autonav.planning.references.sac_pd_reference_v16 import FollowResponseReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=FollowResponseReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_tracking_v17':
        from autonav.planning.references.sac_pd_reference_v17 import StopTrackingReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopTrackingReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stop_reserve_v18':
        from autonav.planning.references.sac_pd_reference_v18 import StopReserveReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StopReserveReference(selector.restart)
    elif configuration.get('command_reference')=='pd_curved_launch_v19':
        from autonav.planning.references.sac_pd_reference_v19 import CurvedLaunchReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=CurvedLaunchReference(selector.restart)
    elif configuration.get('command_reference')=='pd_traffic_stop_band_v20':
        from autonav.planning.references.sac_pd_reference_v20 import TrafficStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=TrafficStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_gentle_launch_v21':
        from autonav.planning.references.sac_pd_reference_v21 import GentleLaunchReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=GentleLaunchReference(selector.restart)
    elif configuration.get('command_reference')=='pd_traffic_stop_launch_v22':
        from autonav.planning.references.sac_pd_reference_v22 import TrafficStopLaunchReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=TrafficStopLaunchReference(selector.restart)
    elif configuration.get('command_reference')=='pd_traffic_stop_clearance_v23':
        from autonav.planning.references.sac_pd_reference_v23 import TrafficStopClearanceReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=TrafficStopClearanceReference(selector.restart)
    elif configuration.get('command_reference')=='pd_aligned_stop_v24':
        from autonav.planning.references.sac_pd_reference_v24 import AlignedStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=AlignedStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_threshold_aligned_stop_v25':
        from autonav.planning.references.sac_pd_reference_v25 import ThresholdAlignedStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ThresholdAlignedStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_approaching_rear_stop_v26':
        from autonav.planning.references.sac_pd_reference_v26 import ApproachingRearStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=ApproachingRearStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_rear_constrained_stop_v27':
        from autonav.planning.references.sac_pd_reference_v27 import RearConstrainedStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=RearConstrainedStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_signed_traffic_stop_v28':
        from autonav.planning.references.sac_pd_reference_v28 import SignedTrafficStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=SignedTrafficStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_stable_rear_stop_v29':
        from autonav.planning.references.sac_pd_reference_v29 import StableRearStopReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=StableRearStopReference(selector.restart)
    elif configuration.get('command_reference')=='pd_refined_candidate_v30':
        from autonav.planning.references.sac_pd_reference_v30 import RefinedCandidateReference
        if selector.restart is None:raise ValueError('command reference requires the original KEEP/FOLLOW fallback')
        selector.restart=RefinedCandidateReference(selector.restart)
    elif configuration.get('command_reference') is not None:
        raise ValueError('unknown command reference version')
    if configuration.get('post_lateral_follow'):
        if (configuration['post_lateral_follow']!='retain_physical_route_v1'
                or configuration.get('command_reference')!='pd_map_bounded_avoid_v1'):
            raise ValueError('unsupported post-lateral FOLLOW continuity')
        # Retain the target route's constraints, not KEEP's driving objective.
        selector.restart.continue_follow=True
    speed_budget = configuration.get('residual_speed_budget')
    if speed_budget is not None:
        if speed_budget != 'sampled_derivative_v1' or not hasattr(selector.restart, 'residual_offset'):
            raise ValueError('unsupported residual speed budget/reference')
        from autonav.planning.references.sac_residual_speed import ResidualSpeedBudget
        selector.restart = ResidualSpeedBudget(selector.restart)
    if configuration.get('current_lane_progress'):
        from autonav.planning.references.sac_current_lane_progress import CurrentLaneProgress
        if configuration['current_lane_progress'] not in ('acceleration_floor_v1','protect_current_speed_v2','all_longitudinal_v3','balanced_stop_clearance_v4'):
            raise ValueError('unsupported current lane progress trial')
        selector.restart=CurrentLaneProgress(selector.restart,
            protect_current_speed=configuration['current_lane_progress']=='protect_current_speed_v2',
            include_stop=configuration['current_lane_progress'] in ('all_longitudinal_v3','balanced_stop_clearance_v4'),
            balance_stop_clearance=configuration['current_lane_progress']=='balanced_stop_clearance_v4')
    if configuration.get('stop_approach_objective'):
        if configuration['stop_approach_objective'] != 'configured_comfort_v1':
            raise ValueError('unsupported STOP approach objective')
        from autonav.planning.references.sac_stop_approach import ConfiguredStopApproach
        selector.restart=ConfiguredStopApproach(selector.restart)
    if configuration.get('stop_feasibility'):
        from autonav.planning.references.sac_stop_feasibility import StopFeasibilityReference
        option=configuration['stop_feasibility']
        if option not in ('traffic_progress_v1','rest_objective_v1','progress_and_rest_v1','traffic_progress_rest_v2','traffic_progress_pd_v3','traffic_progress_finite_stop_v4'):
            raise ValueError('unsupported STOP feasibility trial')
        selector.restart=StopFeasibilityReference(selector.restart,
            progress=option!='rest_objective_v1',
            rest=option not in ('traffic_progress_v1','traffic_progress_pd_v3','traffic_progress_finite_stop_v4'),
            traffic_only=option in ('traffic_progress_rest_v2','traffic_progress_pd_v3','traffic_progress_finite_stop_v4'),
            finite_stop=option=='traffic_progress_finite_stop_v4')
    if configuration.get('stop_geometry'):
        if configuration['stop_geometry'] not in ('mapped_footprint_pd_v1','mapped_moving_heading_v2'):
            raise ValueError('unsupported STOP geometry trial')
        from autonav.planning.references.sac_stop_corridor import StopCorridorReference
        selector.restart=StopCorridorReference(selector.restart,
            moving_heading=configuration['stop_geometry']=='mapped_moving_heading_v2')
    if configuration.get('stop_residual_kinematics'):
        from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
        if configuration['stop_residual_kinematics']!='ray_search_v1':
            raise ValueError('unsupported STOP residual kinematics trial')
        selector.restart=StopResidualKinematics(selector.restart)
    if configuration.get('avoid_residual_kinematics'):
        from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
        if configuration['avoid_residual_kinematics']!='ray_search_v1':
            raise ValueError('unsupported AVOID residual kinematics trial')
        # Explicit 2026-12-01 comparison approval. The sampled raw action,
        # seven executable candidates and final full checker are unchanged.
        selector.restart=StopResidualKinematics(selector.restart,modes=(Maneuver.AVOID,))
    if configuration.get('avoid_residual_safety'):
        from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
        if configuration['avoid_residual_safety']!='seven_fan_ray_search_v1':
            raise ValueError('unsupported AVOID residual safety trial')
        selector.restart=StopResidualKinematics(selector.restart,modes=(Maneuver.AVOID,),
                                              fan_geometry=selector.geometry)
    if configuration.get('keep_residual_kinematics'):
        from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
        if configuration['keep_residual_kinematics']!='ray_search_v1':
            raise ValueError('unsupported KEEP residual kinematics trial')
        selector.restart=StopResidualKinematics(selector.restart,modes=(Maneuver.KEEP,))
    if configuration.get('follow_residual_safety'):
        from autonav.planning.references.sac_residual_kinematics import StopResidualKinematics
        if configuration['follow_residual_safety']!='seven_fan_ray_search_v1':
            raise ValueError('unsupported FOLLOW residual safety trial')
        selector.restart=StopResidualKinematics(selector.restart,modes=(Maneuver.FOLLOW,),
                                              fan_geometry=selector.geometry)
    if configuration.get('next_anchor_feasibility'):
        if configuration['next_anchor_feasibility']!='static_pd_two_step_v1':
            raise ValueError('unsupported next-anchor feasibility trial')
        from autonav.planning.references.sac_next_anchor import NextAnchorReference
        selector.restart=NextAnchorReference(selector.restart)
    if configuration.get('finite_map_generation'):
        if (configuration['finite_map_generation'] not in (
                'physical_room_consistent_suffix_v1','physical_room_scoped_next_v2',
                'physical_room_conditional_next_v3')
                or configuration.get('command_reference')!='pd_map_bounded_avoid_v1'):
            raise ValueError('unsupported finite-map generation trial')
        from autonav.planning.references.sac_finite_map_reference import FiniteMapReference
        selector.restart=FiniteMapReference(selector.restart,
            low_speed_next_anchor=configuration['finite_map_generation']=='physical_room_scoped_next_v2',
            conditional_next_anchor=configuration['finite_map_generation']=='physical_room_conditional_next_v3')
    return selector
