"""Explicit version-to-implementation registry; historical choices stay available.

Entries also retain the original missing-fallback error for each version.
The fan configuration applies optional wrappers in their original order.
"""

REFERENCE_TYPES = {
    'pd_map_bounded_avoid_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'MapBoundedAvoidReference',
        'command reference requires restart fallback'),
    'pd_stop_rest_objective_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'StopRestObjectiveReference',
        'command reference requires restart fallback'),
    'pd_one_step_static_feasibility_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'OneStepFeasibleReference',
        'command reference requires restart fallback'),
    'pd_predictive_stop_geometry_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'PredictiveStopGeometryReference',
        'command reference requires restart fallback'),
    'pd_aligned_linear_model_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'AlignedLinearReference',
        'command reference requires restart fallback'),
    'pd_consistent_linear_model_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'ConsistentLinearReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_continued_lateral_physical_v3': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'ContinuedPhysicalReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_time_indexed_avoid_physical_v2': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'PhysicalPredictiveAvoidReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_time_indexed_avoid_v1': (
        'autonav.planning.references.sac_predictive_avoid_reference', 'PredictiveAvoidReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_avoid_braking_v37': (
        'autonav.planning.references.sac_pd_reference_v37', 'AvoidBrakingReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_traffic_aware_avoid_v36': (
        'autonav.planning.references.sac_pd_reference_v36', 'TrafficAwareAvoidReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_avoid_entry_v35': (
        'autonav.planning.references.sac_pd_reference_v35', 'PDEntryReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_avoid_entry_v34': (
        'autonav.planning.references.sac_pd_reference_v34', 'AvoidEntryReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_replanned_lateral_v33': (
        'autonav.planning.references.sac_pd_reference_v33', 'CorridorLateralReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_replanned_lateral_v32': (
        'autonav.planning.references.sac_pd_reference_v32', 'ManeuverLateralReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_replanned_lateral_v31': (
        'autonav.planning.references.sac_pd_reference_v31', 'ReplannedLateralReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'bounded_bicycle_residual_v1': (
        'autonav.planning.references.sac_command_reference', 'CommandAwareReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'interpolant_bounded_residual_v2': (
        'autonav.planning.references.sac_command_reference_v2', 'InterpolantCommandReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'spatial_launch_residual_v3': (
        'autonav.planning.references.sac_command_reference_v3', 'SpatialCommandReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_aware_spatial_residual_v4': (
        'autonav.planning.references.sac_pd_reference', 'PDAwareReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_goal_aware_reference_v5': (
        'autonav.planning.references.sac_pd_reference_v5', 'GoalAwareReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_arrival_reference_v6': (
        'autonav.planning.references.sac_pd_reference_v6', 'StopArrivalReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_horizon_residual_reference_v7': (
        'autonav.planning.references.sac_pd_reference_v7', 'HorizonResidualReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_approach_reference_v8': (
        'autonav.planning.references.sac_pd_reference_v8', 'StopApproachReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_early_stop_reference_v9': (
        'autonav.planning.references.sac_pd_reference_v9', 'EarlyStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_map_end_restart_reference_v10': (
        'autonav.planning.references.sac_pd_reference_v10', 'MapEndRestartReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_bounded_map_end_restart_v11': (
        'autonav.planning.references.sac_pd_reference_v11', 'PDMapEndRestartReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_bounded_stop_approach_v12': (
        'autonav.planning.references.sac_pd_reference_v12', 'PDStopApproachReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_jerk_headroom_v13': (
        'autonav.planning.references.sac_pd_reference_v13', 'StopJerkHeadroomReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_settling_v14': (
        'autonav.planning.references.sac_pd_reference_v14', 'StopSettlingReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_conservative_stop_settling_v15': (
        'autonav.planning.references.sac_pd_reference_v15', 'ConservativeStopSettlingReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_follow_response_v16': (
        'autonav.planning.references.sac_pd_reference_v16', 'FollowResponseReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_tracking_v17': (
        'autonav.planning.references.sac_pd_reference_v17', 'StopTrackingReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stop_reserve_v18': (
        'autonav.planning.references.sac_pd_reference_v18', 'StopReserveReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_curved_launch_v19': (
        'autonav.planning.references.sac_pd_reference_v19', 'CurvedLaunchReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_traffic_stop_band_v20': (
        'autonav.planning.references.sac_pd_reference_v20', 'TrafficStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_gentle_launch_v21': (
        'autonav.planning.references.sac_pd_reference_v21', 'GentleLaunchReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_traffic_stop_launch_v22': (
        'autonav.planning.references.sac_pd_reference_v22', 'TrafficStopLaunchReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_traffic_stop_clearance_v23': (
        'autonav.planning.references.sac_pd_reference_v23', 'TrafficStopClearanceReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_aligned_stop_v24': (
        'autonav.planning.references.sac_pd_reference_v24', 'AlignedStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_threshold_aligned_stop_v25': (
        'autonav.planning.references.sac_pd_reference_v25', 'ThresholdAlignedStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_approaching_rear_stop_v26': (
        'autonav.planning.references.sac_pd_reference_v26', 'ApproachingRearStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_rear_constrained_stop_v27': (
        'autonav.planning.references.sac_pd_reference_v27', 'RearConstrainedStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_signed_traffic_stop_v28': (
        'autonav.planning.references.sac_pd_reference_v28', 'SignedTrafficStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_stable_rear_stop_v29': (
        'autonav.planning.references.sac_pd_reference_v29', 'StableRearStopReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
    'pd_refined_candidate_v30': (
        'autonav.planning.references.sac_pd_reference_v30', 'RefinedCandidateReference',
        'command reference requires the original KEEP/FOLLOW fallback'),
}
