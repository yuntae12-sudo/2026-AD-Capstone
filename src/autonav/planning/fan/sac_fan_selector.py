"""Shared hybrid selector for fixed-weight evaluation and opt-in collection."""
from dataclasses import asdict
import time
import numpy as np

from autonav.contracts.planning import ContractError
from autonav.environment.womd_control.control import Trajectory
from autonav.environment.womd_control.interpolation import interpolation_scope
from autonav.planning.fan.sac_fan import FanGeometry
from autonav.planning.fan.sac_fan_restart import LowSpeedFanReference


class HybridFanSelector:
    def __init__(self, configuration):
        self.geometry = FanGeometry(base_offsets_m=configuration['lateral_offsets_m'],
                                    **configuration.get('fan_geometry', {}))
        self.restart = (LowSpeedFanReference(**configuration['low_speed_restart'])
                        if configuration.get('low_speed_restart') else None)

    def select(self, environment, token, original):
        with interpolation_scope(getattr(environment, 'interpolation_method', 'central_three_point_v1')):
            return self._select(environment, token, original)

    def _select(self, environment, token, original):
        e = environment
        ego = e.planning_anchor(token)
        if original.observation_token != token or original.command_id != e.command.command_id:
            raise ContractError('selector requires the current policy action')
        for actual, expected in [(original.anchor_world_xy, ego.position),
                                 (original.anchor_velocity_world, ego.velocity),
                                 (original.anchor_acceleration_world, ego.acceleration)]:
            if not np.array_equal(actual, expected):
                raise ContractError('selector cannot hide a mismatched policy anchor')
        center = original
        reference = dict(source='SAC_MEAN', active=False)
        before = bool(self.restart.active) if self.restart is not None else False
        if self.restart is not None:
            center, reference = self.restart.center(e, token, original)
        expanded, definition = self.geometry.expand(center.xy_world, ego.yaw, ego.speed)
        offsets = definition['lateral_offsets_m']
        candidates = [center if i == 0 else e.proposal_from_world(
            path, token, sequence=f'fan-{i}', model_version='hybrid-adaptive-fan-v2')
            for i, path in enumerate(expanded)]
        selected, chosen, checks = center, None, []
        objects = e._check_objects()
        for offset, candidate in zip(offsets, candidates):
            started = time.perf_counter()
            check = e._check(Trajectory(candidate), objects)
            checks.append(dict(offset_m=offset, **asdict(check), check_s=time.perf_counter()-started))
            if check.valid:
                selected, chosen = candidate, offset
                break
        detail = dict(tick=e.tick, interpolation_method=getattr(e, 'interpolation_method', 'central_three_point_v1'), selected_offset_m=chosen, checks=checks,
                      fan_geometry=definition, lateral_offsets_m=offsets,
                      center_reference=reference,
                      recovery_mode_before=before,
                      recovery_mode_after=bool(self.restart.active) if self.restart is not None else False,
                      policy_action_changed=selected is not original,
                      original_sac_xy=original.xy_world.tolist(),
                      anchor_world_xy=original.anchor_world_xy.tolist(), anchor_yaw=original.anchor_yaw,
                      anchor_velocity_world=original.anchor_velocity_world.tolist(),
                      anchor_acceleration_world=original.anchor_acceleration_world.tolist(),
                      proposal_candidates=[dict(offset_m=offset,
                          acceleration_bias_mps2=definition['acceleration_bias_mps2'][i],
                          xy_world=candidate.xy_world.tolist())
                          for i,(offset,candidate) in enumerate(zip(offsets,candidates))])
        return selected, detail
