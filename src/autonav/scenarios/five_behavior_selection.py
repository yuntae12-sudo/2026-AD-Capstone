"""Read-only logged-state screening; only a real environment reset certifies rows.

No stop goals, actors, geometry, or trajectories are synthesized. Frame selection
changes only a copied proto's reset index, retaining every original data frame.
"""
from dataclasses import replace
import hashlib
from types import SimpleNamespace

import numpy as np

from autonav.contracts.planning import BehaviorCommand, CommandDraft, Direction, Maneuver, Stage, to_wire
from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
from autonav.environment.womd_control.control import Ego
from autonav.environment.womd_control.geometry import ResetRejected, project, sample
from autonav.scenarios.womd20 import validate_scenario


def development_split(scene_id):
    if not scene_id:
        raise ValueError('missing scene ID')
    bucket = int(hashlib.sha256(('split_v2|' + scene_id).encode()).hexdigest(), 16) % 100
    return ('train' if bucket < 80 else 'validation' if bucket < 90 else 'test'), bucket


def at_frame(scenario, frame):
    """Explicit episode start, never a crop or future-state observation."""
    if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
        raise ValueError('integer start frame required')
    if not max(2, scenario.current_time_index) <= frame < len(scenario.timestamps_seconds) - 50:
        raise ValueError('start frame outside available history/horizon')
    states = scenario.tracks[scenario.sdc_track_index].states
    if not all(s.valid for s in states[frame - 2:]):
        raise ResetRejected('EGO_LOG_VALIDITY_GAP')
    result = type(scenario)()
    result.CopyFrom(scenario)
    result.current_time_index = int(frame)
    return result


def logged_ego(track, frame):
    s = track.states[frame]
    def f32(values):
        return np.asarray(values, np.float32).astype(np.float64)
    values = f32([s.center_x, s.center_y, s.velocity_x, s.velocity_y,
                  s.heading, s.length, s.width])
    if not s.valid or not np.isfinite(values).all() or min(values[-2:]) <= 0:
        raise ResetRejected('INVALID_CURRENT_OBJECT')
    valid = frame > 0 and track.states[frame - 1].valid
    previous = track.states[frame - 1]
    a = (values[2:4] - f32([previous.velocity_x, previous.velocity_y])) / .1 if valid else np.zeros(2)
    return Ego(values[:2], values[2:4], a, bool(valid), *map(float, values[4:]))


class LoggedCandidateProbe(FiveBehaviorEnvironment):
    """Calls production candidate logic without JAX/reset/stepping.

    This is a necessary-condition prefilter only: actual reset also verifies
    collision, road edges, observations, map slots, etc.
    """
    def prepare(self, scenario, frame):
        times = validate_scenario(scenario)
        if np.any(np.abs(np.diff(times) - .1) > .005):
            raise ResetRejected('SOURCE_TIMESTEP_OUTSIDE_TOLERANCE')
        at_frame(scenario, frame)  # validate the unchanged episode window
        self._scenario = scenario
        self.ego_index = int(scenario.sdc_track_index)
        self.start_frame, self.tick, self.revision = int(frame), 0, 0
        self.episode_uid = 'logged-prefilter'
        self.neighbor_errors = {}
        self._logged_objects = {
            int(t.id): logged_ego(t, frame) for i, t in enumerate(scenario.tracks)
            if i != self.ego_index and t.states[frame].valid
        }
        ego = self.ego
        if not 0 <= ego.speed <= 15 or np.linalg.norm(ego.acceleration) > 6:
            raise ResetRejected('INITIAL_STATE_OUTSIDE_ODD')
        if ego.speed >= .01:
            cross = np.cross(ego.velocity, ego.acceleration).item()
            if abs(cross / ego.speed) > 4 + 1e-6:
                raise ResetRejected('INITIAL_LATERAL_ACCELERATION_LIMIT')
            if abs(cross / ego.speed**3) > .3 + 1e-6:
                raise ResetRejected('INITIAL_CURVATURE_LIMIT')
        self.route = self._build_route(scenario, ego, frame)
        self.source_route = self.route
        if np.dot(project(self.route.center, ego.position)[2], ego.velocity) < -.01:
            raise ResetRejected('INITIAL_REVERSE_VELOCITY')
        if ego.speed > min(15, self.route.speed_limit(ego.position)) + 1e-6:
            raise ResetRejected('INITIAL_SPEED_LIMIT')
        draft = CommandDraft(Maneuver.KEEP, self.route.route_id, self.route.lane_ids[0],
            None, None, None, Direction.AUTO, min(10., self.route.speed_limit(ego.position)),
            None, None, None, None, self.route.route_id + ':corridor', 'five_behavior_v1')
        self.command = BehaviorCommand(1, draft, 0, 10, 3, 'screen_only')
        self.feedback = SimpleNamespace(stage=Stage.EXECUTING)
        return self

    def ego_at(self, frame):
        return logged_ego(self._scenario.tracks[self.ego_index], frame)

    def _objects(self):
        return self._logged_objects

    def _neighbors(self, mode):
        candidates = super()._neighbors(mode)
        self.neighbor_errors[mode.value] = dict(self.candidate_errors)
        return candidates

    def step_waypoints(self, *args, **kwargs):
        raise RuntimeError('logged prefilter must never execute policy steps')


def stop_evidence(environment, candidate):
    """Classify native STOP without treating any moving obstacle as a queue.

    Queue speed <=0.5m/s is a data-screening label, not a changed runtime rule.
    Unknown signals and moving-obstacle stops remain visible but unqualified.
    """
    e = environment
    draft, _, reason = candidate
    target_s = project(e.route.center, draft.target_pose_world[:2])[0]
    distance = target_s - project(e.route.center, e.ego.position)[0]
    result = dict(reason=reason, target_distance_m=float(distance),
                  comfortable_stop_distance_m=float(e.ego.speed**2 / (2 * e.settings['stop_comfort_decel_mps2'])),
                  classification='UNCLASSIFIED_NATIVE_STOP', qualifies=False)
    if reason and reason.startswith('signal:'):
        lane_id = int(reason.split(':')[1])
        light = e._signals().get(lane_id)
        state = int(light.state) if light is not None else None
        result.update(lane_id=lane_id, signal_state=state)
        if state in (1, 4):
            result.update(classification='SIGNAL_RED', qualifies=True)
        elif state in (2, 5, 7, 8):
            result.update(classification='SIGNAL_CAUTION_OR_FLASHING', qualifies=True)
        else:
            result.update(classification='SIGNAL_UNKNOWN')
    elif reason and reason.startswith('sign:'):
        result.update(classification='STOP_SIGN', qualifies=True, sign_id=int(reason.split(':')[1]))
    elif reason == 'traffic':
        oid = e._avoid_target()
        obj = e._objects().get(oid)
        track = next((t for t in e._scenario.tracks if int(t.id) == oid), None)
        if obj is not None:
            same_lane = e.route.contains(obj.position, obj.yaw, obj.length, obj.width)
            ahead = project(e.route.center, obj.position)[0] > project(e.route.center, e.ego.position)[0]
            result.update(target_agent_id=oid, target_speed_mps=float(obj.speed),
                          same_lane=bool(same_lane), ahead=bool(ahead))
            if track is not None and track.object_type == 1 and same_lane and ahead and obj.speed <= .5:
                result.update(classification='TRAFFIC_QUEUE', qualifies=True)
            else:
                result.update(classification='OTHER_OBSTRUCTION')
    result['comfort_distance_available'] = bool(
        distance + e.settings['stop_position_tolerance_m'] >= result['comfortable_stop_distance_m'])
    return result


def describe_candidates(e):
    result = {}
    for mode, candidate in e.candidates().items():
        row = dict(command=to_wire(candidate[0]), eligible=True)
        if mode == Maneuver.STOP:
            row['evidence'] = stop_evidence(e, candidate)
            row['eligible'] = row['evidence']['qualifies'] and row['evidence']['comfort_distance_available']
        result[mode.value] = row
    return result
