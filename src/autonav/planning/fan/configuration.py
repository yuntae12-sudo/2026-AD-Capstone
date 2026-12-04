"""Build the current command reference or an explicit historical comparison."""

from autonav.contracts.planning import Maneuver
from importlib import import_module
from autonav.planning.references.registry import REFERENCE_TYPES


def command_selector(configuration):
    from autonav.planning.fan.sac_fan_selector import HybridFanSelector
    selector=HybridFanSelector(configuration)
    keep_bounds=configuration.get('keep_progress_bounds')
    if keep_bounds is not None and (keep_bounds!='checker_forecast_v1'
            or configuration.get('command_reference')!='pd_map_bounded_avoid_v1'):
        raise ValueError('unsupported KEEP forecast generation trial')
    if configuration.get('avoid_residual_safety') and configuration.get('avoid_residual_kinematics'):
        raise ValueError('AVOID full safety replaces, rather than stacks with, kinematic residual projection')
    version = configuration.get('command_reference')
    if version is not None:
        spec = REFERENCE_TYPES.get(version) if isinstance(version, str) else None
        if spec is None:
            raise ValueError('unknown command reference version')
        module, name, missing_restart = spec
        if selector.restart is None:
            raise ValueError(missing_restart)
        if keep_bounds:
            from autonav.planning.references.command_reference import CommandReference
            reference_type = CommandReference
        else:
            reference_type = getattr(import_module(module), name)
        selector.restart = reference_type(selector.restart)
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
