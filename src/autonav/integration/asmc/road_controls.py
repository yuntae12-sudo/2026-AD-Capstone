"""Observed WOMD road controls and stop-sign service for native behavior.

Uses the common stop position, speed and dwell contract. A sign is released
only after measured standstill at its target; a red/unknown light is never
released by dwell. No logged future state or PPO action enters this adapter.
"""
from dataclasses import dataclass, field

import numpy as np

from autonav.scenarios.road_geometry import project, sample


@dataclass
class RoadControlObserver:
    dwell: dict = field(default_factory=dict)
    last_tick: int = -1

    def observe(self, environment, *, planner_stop_buffer):
        e = environment
        if not np.isfinite(planner_stop_buffer) or planner_stop_buffer < 0:
            raise ValueError('nonnegative native stop buffer required')
        if e.tick < self.last_tick:
            raise ValueError('road control observer must be reset per episode')
        controls = []
        active = set()
        for distance, point, reason in e._map_stops():
            station = project(e.route.center, point)[0]
            target_s = station-e.ego.length/2-e.settings['stop_line_margin_m']
            target = sample(e.route.center, [target_s])[0]
            if reason.startswith('sign:'):
                active.add(reason)
                stopped = (np.linalg.norm(e.ego.position-target) <= e.settings['stop_position_tolerance_m']
                           and e.ego.speed <= e.settings['stop_speed_tolerance_mps'])
                if e.tick != self.last_tick:
                    previous=self.dwell.get(reason,0) if e.tick==self.last_tick+1 else 0
                    self.dwell[reason] = previous+1 if stopped and e.tick>0 else 0
                if self.dwell.get(reason, 0) >= e.settings['completion_dwell_ticks']:
                    e.stop_sign_served.add(int(reason.split(':')[1]))
                    continue
            # Frenet subtracts its buffer from the command anchor. Keep the
            # physical line and desired BOX_CENTER stop pose separate.
            command_s = target_s+planner_stop_buffer
            command = sample(e.route.center, [command_s, command_s+.01])
            yaw = float(np.arctan2(*(command[1]-command[0])[::-1]))
            controls.append(dict(reason=reason, line_s=float(station), target_s=float(target_s),
                distance_to_line=float(distance+e.ego.length/2+e.settings['stop_line_margin_m']),
                target_xy=target.tolist(), command_xy=command[0].tolist(), command_yaw=yaw))
        if e.tick != self.last_tick:
            self.dwell = {key:value for key,value in self.dwell.items() if key in active}
        self.last_tick = e.tick
        return dict(controls=controls, served_sign_ids=sorted(e.stop_sign_served),
                    dwell_ticks=dict(self.dwell), source_tick=e.tick,
                    policy='WOMD_ROAD_CONTROL_EXTENSION_COMMON_STOP_CONTRACT')
