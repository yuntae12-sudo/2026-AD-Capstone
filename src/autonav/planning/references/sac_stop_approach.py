"""Opt-in STOP objective using the configured comfort deceleration.

The legacy 0.45 m/s² objective compensated for the old PD response. This
comparison removes that compensation; it does not change PD, stopping targets,
traffic constraints, sampled actions, or the final trajectory safety checks.
"""
from autonav.contracts.planning import Maneuver


class ConfiguredStopApproach:
    def __init__(self, reference):
        self.reference = reference

    @property
    def active(self):
        return self.reference.active

    def center(self, e, token, original):
        if e.command.draft.maneuver != Maneuver.STOP:
            return self.reference.center(e, token, original)
        base = self.reference
        while hasattr(base, 'reference'):
            base = base.reference
        if not hasattr(base, 'approach_deceleration_mps2'):
            raise ValueError('configured STOP approach requires a PD STOP reference')
        previous = base.approach_deceleration_mps2
        owned = 'approach_deceleration_mps2' in vars(base)
        base.approach_deceleration_mps2 = e.settings['stop_comfort_decel_mps2']
        try:
            proposal, detail = self.reference.center(e, token, original)
        finally:
            if owned:
                base.approach_deceleration_mps2 = previous
            else:
                del base.approach_deceleration_mps2
        return proposal, dict(detail, stop_approach_objective='configured_comfort_v1',
                             legacy_compensation_mps2=previous)
