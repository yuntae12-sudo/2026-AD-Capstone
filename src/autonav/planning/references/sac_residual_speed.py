"""Opt-in candidate-generation diagnostic; never changes checker limits/weights.

Budget reference speed for the measured derivative of the added SAC residual.
The triangle-inequality estimate is sampled, not a proof of feasibility; the
unchanged seven-candidate/full swept checker still decides acceptance.
"""
import numpy as np
from autonav.contracts.planning import Maneuver


class ResidualSpeedBudget:
    def __init__(self, reference):
        self.reference = reference

    @property
    def active(self):
        return self.reference.active

    def center(self, e, token, original):
        ref = self.reference
        # This diagnostic addresses the moving KEEP/FOLLOW composition defect.
        # Other command generators remain exactly the approved comparison.
        if e.command.draft.maneuver not in (Maneuver.KEEP, Maneuver.FOLLOW):
            return ref.center(e, token, original)
        capture = {}
        offset = ref.residual_offset
        def remember(*args):
            result = offset(*args)
            capture['offset'] = np.array(result, copy=True)
            return result
        ref.residual_offset = remember
        try:
            first, detail = ref.center(e, token, original)
        finally:
            ref.residual_offset = offset
        if not detail.get('active') or 'offset' not in capture:
            return first, dict(detail, residual_speed_budget_status='REFERENCE_UNAVAILABLE')
        base = e.proposal_from_world(first.xy_world-capture['offset'], token)
        full_tr, base_tr = e._trajectory(first), e._trajectory(base)
        times = np.linspace(full_tr.start, full_tr.start+3., 601)
        budget = float(np.max(np.linalg.norm(full_tr.evaluate(times, 1)-base_tr.evaluate(times, 1), axis=1)))
        if budget == 0.:
            return first, dict(detail, residual_speed_budget_mps=0.)
        # The limit is unchanged; reserve room inside the generated reference.
        ceiling = max(0., e.route.speed_limit(e.ego.position)-budget)
        desired = ref.desired_speed
        ref.desired_speed = lambda env, remaining, value: min(desired(env, remaining, value), ceiling)
        try:
            proposal, adjusted = ref.center(e, token, original)
        finally:
            ref.desired_speed = desired
        if not adjusted.get('active'):
            return first, dict(detail, residual_speed_budget_mps=budget,
                               residual_speed_budget_status='REGENERATION_FAILED_ORIGINAL_RECHECKED')
        return proposal, dict(adjusted, residual_speed_budget_mps=budget,
            reference_speed_ceiling_mps=ceiling,
            residual_speed_budget_status='SAMPLED_DERIVATIVE_BUDGET_FULL_CHECK_REQUIRED')
