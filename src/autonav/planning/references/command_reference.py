"""Canonical command reference for the current SAC handoff configuration.

The public hooks remain mutable because the ordered selector modifiers use
them. Numerical profiles live in longitudinal.py, XY shaping in lateral.py,
and STOP footprint bounds in stop.py. Historical labels in emitted evidence
are preserved for comparison; they do not select a chain of version classes.
"""
from dataclasses import dataclass
import numpy as np

from autonav.contracts.planning import Maneuver
from autonav.scenarios.road_geometry import project
from autonav.planning.references import longitudinal
from autonav.planning.references.longitudinal import (
    pd_reference_speed, stop_approach_speed,
    lateral_entry_speed,
)
from autonav.planning.references.lateral import spatial_residual, command_points
from autonav.planning.references.stop import (
    traffic_stop_distance, reference_stop_excess,
    virtual_stop_excess,
)
from autonav.planning.references.sac_linear_model import linear_candidate_scope


@dataclass
class CommandReference:
    fallback: object
    active: bool = False

    # Preserve proposal/evidence identifiers without retaining version dispatch.
    proposal_version = 'pd-map-bounded-avoid-experimental-v1'
    approach_deceleration_mps2 = .45
    traffic_goal_offset_m = .85
    extended_commands = True
    straight_launch = True
    physical_limits = True
    map_bounded_knots = True

    def continuing(self, e):
        modes = (Maneuver.KEEP, Maneuver.FOLLOW) if getattr(self, 'continue_follow', False) else (Maneuver.KEEP,)
        return (e.command.draft.maneuver in modes and
                getattr(self, 'lateral_recovery_route', None) == (e.token.episode_uid, e.route.route_id))

    def near_end_restart(self, e):
        s = project(e.route.center, e.ego.position)[0]
        return bool(e.command.draft.maneuver == Maneuver.KEEP and e.ego.speed < 1.
                    and 0. < e.route.goal_s-s < 4.)

    def map_end_reserve(self, e):
        return .15 if self.near_end_restart(e) else 1.05

    def settling_reserve_release(self, e):
        return bool(e.command.draft.maneuver == Maneuver.STOP and e.ego.speed < .5
                    and np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]) < 1.)

    def rear_braking_traffic_stop(self, e):
        """Historical hook name: qualification is approaching rear, not braking."""
        if (e.command.draft.maneuver != Maneuver.STOP or e.stop_reasons != {'traffic'}
                or e._map_stops()):
            return False
        forward = np.array([np.cos(e.ego.yaw), np.sin(e.ego.yaw)])
        normal = np.array([-forward[1], forward[0]])
        return any(-30. < float((o.position-e.ego.position)@forward) < 0.
                   and abs(float((o.position-e.ego.position)@normal)) <= (e.ego.width+o.width)/2+.3
                   and float(o.velocity@forward) > .1 for o in e._check_objects())


    def desired_speed(self, e, remaining, desired):
        return longitudinal.desired_speed(self, e, remaining, desired)

    def desired_acceleration(self, e, desired):
        return float(np.clip((desired-e.ego.speed)*.8, -2., 1.5))

    def stop_profile_budget(self, e, budget):
        return budget

    def goal_distance(self, e):
        return max(0., traffic_stop_distance(e, e.settings['stop_position_tolerance_m']-.01)
                   -getattr(self, 'stop_bound_correction', 0.))

    def make_distances(self, e, speed, acceleration, desired, next_speed, remaining, budget):
        return longitudinal.make_distances(self, e, speed, acceleration, desired, next_speed, remaining, budget)

    def align_profile(self, e, distances):
        from autonav.planning.references.lateral import low_speed_constraint_times
        from autonav.planning.references.sac_lateral_profile import bounded_lateral_profile
        return bounded_lateral_profile(e, distances, extra_times=low_speed_constraint_times(e.ego, distances))

    def make_points(self, e, distances):
        return command_points(self, e, distances)

    def residual_offset(self, e, speeds, residual, forward, normal):
        gain = float(np.clip((np.min(speeds)-.2)/1.8, 0., 1.)**3)
        return gain*residual

    def _generate_with_diagnostics(self, e, token, original):
        self.rear_constraint = dict(active=False)
        self.alignment_status = 'NOT_GENERATED'
        proposal, detail = self._generate(e, token, original)
        if e.command.draft.maneuver == Maneuver.STOP and 'known_distance_m' in detail:
            detail = dict(detail, generator_jerk_budget_mps3=self.stop_profile_budget(e, detail['generator_jerk_budget_mps3']))
        return proposal, dict(detail, rule_assistance=True, not_a_learned_policy_improvement=True,
            residual_attenuation='uniform_over_predicted_horizon',
            approach_deceleration_mps2=self.approach_deceleration_mps2,
            straight_pd_distance_constraint=self.near_end_restart(e),
            stop_pd_distance_constraint=e.command.draft.maneuver == Maneuver.STOP,
            settling_stop=bool(getattr(self, 'settling_stop_key', None) == (e.episode_uid, e.command.command_id)),
            settling_generator_reserve_release_m=.25 if self.settling_reserve_release(e) else 0.,
            low_speed_curved_launch=self.near_end_restart(e), traffic_goal_offset_m=self.traffic_goal_offset_m,
            approach_alignment=self.alignment_status,
            rear_approaching_traffic_stop=self.rear_braking_traffic_stop(e),
            rear_position_constraint=self.rear_constraint)

    def _refine_stop(self, e, token, original):
        self.stop_bound_correction = 0.
        refinements = 0
        bounds = []
        proposal, detail = self._generate_with_diagnostics(e, token, original)
        if e.command.draft.maneuver == Maneuver.STOP and e.stop_reasons == {'traffic'} and not e._map_stops():
            for _ in range(2):
                if detail.get('source') != 'COMMAND_AWARE_REFERENCE':
                    break
                reference_excess = reference_stop_excess(e, proposal)
                virtual_excess = virtual_stop_excess(e, proposal)
                bounds.append(dict(reference_excess_m=reference_excess, virtual_excess_m=virtual_excess))
                excess = max(reference_excess, virtual_excess)
                if excess <= 1e-6:
                    break
                self.stop_bound_correction += excess+.003
                refinements += 1
                proposal, detail = self._generate_with_diagnostics(e, token, original)
        if e.command.draft.maneuver in (Maneuver.MERGE, Maneuver.AVOID):
            detail['generator_jerk_budget_mps3'] = 4.
        return proposal, dict(detail, stop_bound_refinements=refinements,
                              stop_bound_correction_m=self.stop_bound_correction, stop_bound_checks=bounds)

    def _continued_center(self, e, token, original):
        self.progress_envelope = None
        self.avoid_progress_limit = None
        proposal, detail = self._refine_stop(e, token, original)
        if e.command.draft.maneuver == Maneuver.AVOID:
            detail['generator_jerk_budget_mps3'] = 16.
        return proposal, dict(detail, avoid_progress_limit_m=self.avoid_progress_limit,
            progress_envelope=self.progress_envelope, coordinate_jerk_cap_removed=True,
            lateral_physics_refinement=True, continued_lateral_physics=self.continuing(e))

    def center(self, e, token, original):
        self.keep_forecast_bounds = dict(active=False)
        with linear_candidate_scope():
            proposal, detail = self._continued_center(e, token, original)
        initial = (proposal, detail)
        assumed = None
        seen = set()
        history = []
        while detail.get('active', False):
            tr = e._trajectory(proposal)
            actual = None
            if tr.edited_indices:
                first = tr.edited_indices[0]
                actual = (first, bool(first == 1 and np.array_equal(tr.evaluate(tr.start+.1), proposal.anchor_world_xy)))
            history.append(dict(assumed=assumed, actual=actual))
            if actual == assumed:
                status = 'CONSISTENT'
                break
            if actual in seen:
                proposal, detail = initial
                status = 'ALIGNMENT_CYCLE_RAW_FALLBACK'
                break
            seen.add(actual)
            assumed = actual
            with linear_candidate_scope(actual):
                proposal, detail = self._continued_center(e, token, original)
        else:
            status = 'REFERENCE_UNAVAILABLE'
        return proposal, dict(detail, alignment_refinement=history, alignment_status=status,
            candidate_model='affine_fixed_observed_suffix', execution_alignment='unchanged_full_xy',
            stop_alignment_scope='entire_predicted_horizon', map_bounded_avoid_knots=True,
            action_semantics='pd_map_bounded_avoid_experimental_v1',
            keep_forecast_generation='checker_forecast_v1', keep_forecast_bounds=self.keep_forecast_bounds,
            **({'current_lane_bounds':self.current_lane_bounds} if getattr(self,'current_lane_bounds',None) else {}))

    def _generate(self,e,token,original):
        mode=e.command.draft.maneuver
        if mode in (Maneuver.MERGE,Maneuver.AVOID):
            self.lateral_recovery_route=(token.episode_uid,e.target_route.route_id)
        continuing=(mode==Maneuver.KEEP and getattr(self,'lateral_recovery_route',None)==
                    (token.episode_uid,e.route.route_id))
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
