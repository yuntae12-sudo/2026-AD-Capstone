"""Explicit trial correcting time/order loss and coordinate-jerk overconstraint."""
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_pd_reference_v25 import low_speed_constraint_times
from autonav.planning.references.sac_pd_reference_v30 import RefinedCandidateReference
from autonav.planning.references.sac_pd_reference_v37 import AvoidBrakingReference
from autonav.planning.references.sac_pd_corridor_lateral import pd_corridor_lateral_profile
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope


class PredictiveAvoidReference(AvoidBrakingReference):
    proposal_version='pd-time-indexed-avoid-experimental-v1'
    physical_limits=False
    map_bounded_knots=False

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver!=Maneuver.AVOID:
            return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)
        bounds=target_lane_progress_envelope(e,remaining)
        self.progress_envelope=dict(minimum_m=bounds.minimum.tolist(),maximum_m=bounds.maximum.tolist(),
                                    front_count=bounds.front_count,rear_count=bounds.rear_count)
        return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,e.memory,16.,
            longitudinal_kp=e.longitudinal_kp,minimum_positions=bounds.minimum,
            maximum_positions=bounds.maximum)

    def make_points(self,e,distances):
        points,speeds=RefinedCandidateReference.make_points(self,e,distances)
        if e.command.draft.maneuver==Maneuver.AVOID:
            shaped=pd_corridor_lateral_profile(e,distances,
                extra_times=low_speed_constraint_times(e.ego,distances),coordinate_jerk_limit=None,
                physical_limits=self.physical_limits,map_bounded_knots=self.map_bounded_knots)
            self.alignment_status='LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
            if shaped is not None:points=shaped
        return points,speeds

    def center(self,e,token,original):
        self.progress_envelope=None
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_time_indexed_avoid_experimental_v1',
            progress_envelope=self.progress_envelope,coordinate_jerk_cap_removed=True)


class PhysicalPredictiveAvoidReference(PredictiveAvoidReference):
    proposal_version='pd-time-indexed-avoid-physical-experimental-v2'
    physical_limits=True

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,lateral_physics_refinement=True,
            action_semantics='pd_time_indexed_avoid_physical_experimental_v2')


class ContinuedPhysicalReference(PhysicalPredictiveAvoidReference):
    """Keep the same constrained representation after a lateral task completes.

    The existing command becomes KEEP on the target route. Do not discard the
    trajectory/PD constraints merely because the maneuver-complete bit changed.
    """
    proposal_version='pd-continued-lateral-physical-experimental-v3'

    def continuing(self,e):
        modes=(Maneuver.KEEP,Maneuver.FOLLOW) if getattr(self,'continue_follow',False) else (Maneuver.KEEP,)
        return (e.command.draft.maneuver in modes and
                getattr(self,'lateral_recovery_route',None)==(e.token.episode_uid,e.route.route_id))

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if not self.continuing(e):
            return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)
        bounds=target_lane_progress_envelope(e,remaining)
        self.progress_envelope=dict(minimum_m=bounds.minimum.tolist(),maximum_m=bounds.maximum.tolist(),
                                    front_count=bounds.front_count,rear_count=bounds.rear_count)
        return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,e.memory,16.,
            longitudinal_kp=e.longitudinal_kp,minimum_positions=bounds.minimum,
            maximum_positions=bounds.maximum)

    def make_points(self,e,distances):
        if not self.continuing(e):return super().make_points(e,distances)
        points,speeds=RefinedCandidateReference.make_points(self,e,distances)
        shaped=pd_corridor_lateral_profile(e,distances,
            extra_times=low_speed_constraint_times(e.ego,distances),coordinate_jerk_limit=None,
            physical_limits=True)
        self.alignment_status='LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
        return (points if shaped is None else shaped),speeds

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,continued_lateral_physics=self.continuing(e),
            action_semantics='pd_continued_lateral_physical_experimental_v3')


class ConsistentLinearReference(ContinuedPhysicalReference):
    proposal_version='pd-consistent-linear-model-experimental-v1'

    def center(self,e,token,original):
        from autonav.planning.references.sac_linear_model import linear_candidate_scope
        with linear_candidate_scope():
            proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,candidate_model='affine_without_suffix_alignment',
            execution_alignment='unchanged_full_xy',
            action_semantics='pd_consistent_linear_model_experimental_v1')


class AlignedLinearReference(ConsistentLinearReference):
    """Reconcile the solver with the unchanged full-XY stationary alignment.

    Each observed suffix is an affine regime. A cycle falls back to the raw
    candidate, and the ordinary selector still performs every safety check.
    No extra policy samples or executable fan candidates are introduced.
    """
    proposal_version='pd-aligned-linear-model-experimental-v1'

    def center(self,e,token,original):
        from autonav.planning.references.sac_linear_model import linear_candidate_scope
        import numpy as np
        proposal,detail=super().center(e,token,original)
        initial=(proposal,detail)
        assumed=None;seen=set();history=[]
        while detail.get('active',False):
            tr=e._trajectory(proposal)
            actual=None
            if tr.edited_indices:
                first=tr.edited_indices[0]
                actual=(first,bool(first==1 and np.array_equal(tr.evaluate(tr.start+.1),
                                                               proposal.anchor_world_xy)))
            history.append(dict(assumed=assumed,actual=actual))
            if actual==assumed:
                status='CONSISTENT';break
            if actual in seen:
                proposal,detail=initial;status='ALIGNMENT_CYCLE_RAW_FALLBACK';break
            seen.add(actual);assumed=actual
            with linear_candidate_scope(actual):
                proposal,detail=ContinuedPhysicalReference.center(self,e,token,original)
        else:
            status='REFERENCE_UNAVAILABLE'
        return proposal,dict(detail,alignment_refinement=history,alignment_status=status,
            candidate_model='affine_fixed_observed_suffix',execution_alignment='unchanged_full_xy',
            action_semantics='pd_aligned_linear_model_experimental_v1')


class PredictiveStopGeometryReference(AlignedLinearReference):
    """Apply STOP geometry constraints across the whole predicted horizon.

    A moving car may stop within its proposed 3 s path. Its current speed must
    not disable constraints on the slow part of that future trajectory.
    """
    proposal_version='pd-predictive-stop-geometry-experimental-v1'

    def make_points(self,e,distances):
        points,speeds=super().make_points(e,distances)
        if e.command.draft.maneuver==Maneuver.STOP and self.alignment_status=='NOT_REQUIRED':
            shaped=self.align_profile(e,distances)
            self.alignment_status='LP_INFEASIBLE' if shaped is None else 'SHAPED_FULL_CHECK_REQUIRED'
            if shaped is not None:points=shaped
        return points,speeds

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,stop_alignment_scope='entire_predicted_horizon',
            action_semantics='pd_predictive_stop_geometry_experimental_v1')


class MapBoundedAvoidReference(PredictiveStopGeometryReference):
    """Opt-in AVOID solve bounded by the map rather than an ego-axis 4m box."""
    map_bounded_knots=True
    proposal_version='pd-map-bounded-avoid-experimental-v1'

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,map_bounded_avoid_knots=True,
            action_semantics='pd_map_bounded_avoid_experimental_v1')


class StopRestObjectiveReference(PredictiveStopGeometryReference):
    """Comparison: target rest when the existing STOP speed objective is zero.

    Proportional speed-error braking can exhaust the fixed STOP band before
    reaching rest. Let the unchanged bounded solver choose the closest feasible
    first reference to zero instead. This does not bypass its acceleration,
    jerk, rear-clearance or distance constraints, or the full path checker.
    """
    proposal_version='pd-stop-rest-objective-experimental-v1'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if e.command.draft.maneuver==Maneuver.STOP and desired==0.:
            next_speed=0.
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        active=e.command.draft.maneuver==Maneuver.STOP and detail.get('desired_speed_mps')==0.
        return proposal,dict(detail,stop_rest_objective=active,
            solver_first_reference_speed_mps=0. if active else detail.get('requested_first_reference_speed_mps'),
            action_semantics='pd_stop_rest_objective_experimental_v1')


class OneStepFeasibleReference(AlignedLinearReference):
    proposal_version='pd-one-step-static-feasibility-experimental-v1'

    def center(self,e,token,original):
        from autonav.planning.references.sac_pd_viability import one_step_scope
        with one_step_scope() as history:
            proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,one_step_feasibility=history,
            action_semantics='pd_one_step_static_feasibility_experimental_v1')
