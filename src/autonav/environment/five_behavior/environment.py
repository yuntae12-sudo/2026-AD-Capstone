"""Opt-in five-command Waymax environment, sharing the original checker and PD.

No PPO network is loaded here. Candidate tokens expose the interface to either a
scripted command supplier or a future five-action PPO. Legacy SAC remains opt-in
separate. Missing or ambiguous map surfaces never become drivable corridors.
"""
from autonav.paths import repository_root
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import numpy as np
from autonav.contracts.planning import BehaviorCommand, CommandRequest, ContractError, Direction, DT, ExecutionFeedback, ExecutionRequest, Maneuver, Receipt, RejectionReason, Source, Stage, TerminalReason, to_wire
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from autonav.safety.types import CheckResult
from autonav.control.pd import emergency, pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import box, project, sample, wrap
from autonav.environment.five_behavior.geometry import LaneChangeCorridor, choose_avoid, surrounding_sectors
from autonav.environment.five_behavior.routes import mapped_route, merge_join, control_lane_ids

DEFAULT_CONFIG = repository_root() / 'configs/experiments/sac_five_behavior_v1.json'


class FiveBehaviorEnvironment(SACPlanningEnvironment):
    def __init__(self, configuration=DEFAULT_CONFIG):
        super().__init__()
        self.settings = json.loads(Path(configuration).read_text())
        if self.settings.get('stop_goal_binding','map_first_v1') not in ('map_first_v1','nearest_relevant_v2'):
            raise ValueError('unsupported STOP goal binding')
        if self.settings.get('follow_target_order','center_ahead_v1') not in ('center_ahead_v1','physical_front_rear_v2'):
            raise ValueError('unsupported FOLLOW target order')
        if self.settings.get('experimental_traffic'):
            from autonav.environment.five_behavior.reactive_rear import validate_trial
            validate_trial(self.settings['experimental_traffic'])
        if self.settings.get('mapped_boundary_projection','legacy_v1') not in ('legacy_v1','connected_endpoint_v2'):
            raise ValueError('unsupported mapped boundary projection')
        if self.settings.get('avoid_completion', 'passed_target_v1') not in ('passed_target_v1', 'safe_evasion_v2'):
            raise ValueError('unsupported AVOID completion semantics')
        if self.settings['version'] != 'five_behavior_v1':
            raise ValueError('unsupported five-behavior configuration')
        if self.settings.get('obstruction_binding','legacy_v1') not in ('legacy_v1','current_obstruction_v2','current_obstruction_v3'):
            raise ValueError('unsupported obstruction binding')
        self.configuration_sha256 = hashlib.sha256(Path(configuration).read_bytes()).hexdigest()
        prediction = self.settings.get('experimental_prediction', {})
        velocity_trial=self.settings.get('experimental_prediction_velocity',{})
        if velocity_trial and (velocity_trial.get('status')!='COMPARISON_ONLY_NOT_ADOPTED'
                or velocity_trial.get('model')!='observed_rear_position_linear_v1'
                or velocity_trial.get('modes')!=['KEEP']
                or prediction.get('model')!='observed_rear_braking_window_v3'):
            raise ValueError('velocity comparison requires KEEP and existing braking-window model')
        if prediction and (prediction.get('status') != 'COMPARISON_ONLY_NOT_ADOPTED'
                           or prediction.get('model') not in ('observed_rear_half_braking_v1','observed_rear_braking_trend_v2','observed_rear_braking_window_v3','observed_rear_motion_window_v4','observed_rear_position_braking_v5')):
            raise ValueError('prediction override requires the supported comparison-only model')
        release = self.settings.get('experimental_stop_release', {})
        if release and (release.get('status') != 'COMPARISON_ONLY_NOT_ADOPTED'
                        or release.get('model') not in ('current_front_clearance_v1','available_progress_v2')):
            raise ValueError('STOP release override requires comparison-only current clearance')
        lead_trial = self.settings.get('experimental_lead_binding', {})
        if lead_trial and (lead_trial.get('status') != 'COMPARISON_ONLY_NOT_ADOPTED'
                           or lead_trial.get('model') != 'lane_occupancy_v1'):
            raise ValueError('lead binding override requires comparison-only lane occupancy')
        interpolation_trial = self.settings.get('experimental_interpolation', {})
        self.interpolation_method = 'central_three_point_v1'
        if interpolation_trial:
            if (interpolation_trial.get('status') != 'COMPARISON_ONLY_NOT_ADOPTED'
                    or interpolation_trial.get('model') != 'local_five_point_v1'):
                raise ValueError('interpolation override requires the supported comparison-only model')
            self.interpolation_method = interpolation_trial['model']
        control_trial = self.settings.get('experimental_pd', {})
        if control_trial:
            if control_trial.get('status') != 'COMPARISON_ONLY_NOT_ADOPTED':
                raise ValueError('PD override requires explicit comparison-only status')
            gain = control_trial.get('longitudinal_kp')
            if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not np.isfinite(gain) or not 0 < gain <= 20:
                raise ValueError('experimental longitudinal_kp must be in (0, 20]')
            self.longitudinal_kp = float(gain)
        for k, v in self.settings.items():
            if isinstance(v, (float, int)) and (not np.isfinite(v) or v <= 0):
                raise ValueError('positive finite setting required: ' + k)
        self._reset_lifecycle()

    def _reset_lifecycle(self):
        self.traffic_experiment = None
        self.dwell = 0
        self.completion_event = False
        self.completed_keys = set()
        self.stop_reasons = set()
        self.stop_pose = None
        self.resume_mode = Maneuver.FOLLOW
        self.stop_sign_served = set()
        self.known_signals = {}
        self.command_start_s = 0.
        self.command_start_tick = 0
        self._active_stop_lines = []
        self.mission_goal = None
        self.target_route = self.source_route = None
        self.candidate_errors = {}
        self.transition_events = []
        self._candidate_cache = None

    def _prediction_objects(self, objects):
        model=self.settings.get('experimental_prediction',{}).get('model')
        count=11 if model in ('observed_rear_braking_window_v3','observed_rear_motion_window_v4','observed_rear_position_braking_v5') else (6 if model=='observed_rear_braking_trend_v2' else 3)
        if not model or self.frame < count-1:
            return super()._prediction_objects(objects)
        from autonav.environment.five_behavior.prediction import observed_rear_deceleration
        from autonav.environment.five_behavior.prediction_trend import observed_rear_braking_trend
        from autonav.environment.five_behavior.prediction_window import observed_rear_braking_window
        from autonav.environment.five_behavior.prediction_acceleration import observed_rear_acceleration_window
        estimate=(observed_rear_braking_window if count==11 else
                  observed_rear_braking_trend if count==6 else observed_rear_deceleration)
        history = self._host_trajectory
        indices = {int(oid): i for i, oid in enumerate(self._state.object_metadata.ids)}
        result = []
        for oid, other in objects.items():
            index = indices.get(int(oid))
            if index is None:
                result.append(other)
                continue
            frames = slice(self.frame-count+1, self.frame+1)
            velocities = np.c_[history.vel_x[index, frames], history.vel_y[index, frames]]
            deceleration = estimate(self.ego, other, velocities,
                                                      history.valid[index, frames])
            if model=='observed_rear_position_braking_v5':
                from autonav.environment.five_behavior.prediction_position import observed_rear_position_braking
                positions=np.c_[history.x[index,frames],history.y[index,frames]]
                deceleration=observed_rear_position_braking(self.ego,other,velocities,positions,
                                                           history.valid[index,frames])
            acceleration=(observed_rear_acceleration_window(self.ego,other,velocities,history.valid[index,frames])
                          if model=='observed_rear_motion_window_v4' else 0.)
            velocity=other.velocity
            if (self.settings.get('experimental_prediction_velocity')
                    and getattr(self,'command',None) is not None
                    and self.command.draft.maneuver==Maneuver.KEEP):
                from autonav.environment.five_behavior.prediction_velocity import observed_rear_position_velocity
                positions=np.c_[history.x[index,frames],history.y[index,frames]]
                velocity=observed_rear_position_velocity(self.ego,other,positions,history.valid[index,frames])
            result.append(replace(other,velocity=velocity,prediction_deceleration_mps2=deceleration,
                                  prediction_acceleration_mps2=acceleration))
        return result

    def reset(self, scene_key, seed=0, provider_spec='fixed_keep'):
        self._reset_lifecycle()
        boundary = super().reset(scene_key, seed, provider_spec)
        self.source_route = self.route
        if self.settings.get('experimental_traffic'):
            from autonav.environment.five_behavior.reactive_rear import attach
            attach(self, seed)
        return self._boundary()

    def _build_route(self, scenario, ego, frame):
        route=mapped_route(scenario, ego, frame)
        self.mission_goal=sample(route.center,route.goal_s)
        if self.settings.get('mapped_boundary_projection')=='connected_endpoint_v2':
            # Compare map interpretation at the identical original destination.
            # Do not silently lengthen the mission or admit legacy-invalid starts.
            route=mapped_route(scenario,ego,frame,goal_world=self.mission_goal,connected_endpoints=True)
        self.command_start_s=route.start_s
        return route

    def _lane(self):
        lanes = {int(f.id): f.lane for f in self._scenario.map_features if f.HasField('lane')}
        choices = []
        route = self.route.source if isinstance(self.route, LaneChangeCorridor) else self.route
        for lane_id in route.lane_ids:
            lane = lanes[lane_id]
            xy = np.array([(p.x, p.y) for p in lane.polyline])
            _, nearest, tangent = project(xy, self.ego.position)
            choices.append((np.linalg.norm(nearest-self.ego.position), lane_id, tangent))
        _, lane_id, _ = min(choices, key=lambda row: (row[0], row[1]))
        return lane_id, lanes[lane_id], lanes

    def _lead(self):
        e = self.ego
        s = project(self.route.center, e.position)[0]
        candidates = []
        types = {int(t.id): int(t.object_type) for t in self._scenario.tracks}
        for oid, other in self._objects().items():
            os, _, tangent = project(self.route.center, other.position)
            occupied = self.route.contains(other.position, other.yaw, other.length, other.width)
            if self.settings.get('experimental_lead_binding'):
                from autonav.environment.five_behavior.obstruction import occupies_route
                occupied = occupies_route(self.route, other)
            if (types.get(oid) == 1 and os > s and occupied
                    and abs(wrap(other.yaw-np.arctan2(tangent[1], tangent[0]))) < np.pi/6):
                if self.settings.get('follow_target_order') == 'physical_front_rear_v2':
                    from autonav.safety.trajectory import _following_order
                    # A newly bound FOLLOW must satisfy the same physical order
                    # as the checker at t=0. A car alongside may have its center
                    # ahead while its rear is already behind our front. It stays
                    # in _objects() and all collision/obstruction checks.
                    # Desired headway remains a reward, not a binding threshold.
                    if not _following_order([e], self.route, other, [0.])[0]:
                        continue
                candidates.append((os-s, oid))
        return min(candidates)[1] if candidates else None

    def set_stop_goal(self, pose, reasons=('traffic',), resume=Maneuver.FOLLOW):
        """Set an immutable target. Traffic/map causes use current observations.

        Other causes require clear_stop_reason from the external command supplier.
        Changing a pending target invalidates tokens; an active target cannot change.
        """
        pose = np.asarray(pose, np.float64)
        if pose.shape != (3,) or not np.isfinite(pose).all() or not reasons:
            raise ContractError('stop goal needs finite XY/yaw and at least one reason')
        if self.command.draft.maneuver == Maneuver.STOP:
            raise ContractError('active stop target is immutable')
        if self.feedback.stage == Stage.COMMITTED:
            raise ContractError('cannot change stop target during committed maneuver')
        if resume not in (Maneuver.KEEP, Maneuver.FOLLOW):
            raise ContractError('stop resumes KEEP/FOLLOW only')
        if not self.route.contains(pose[:2], pose[2], self.ego.length, self.ego.width):
            raise ContractError('stop goal outside lane')
        delta = project(self.route.center, pose[:2])[0] - project(self.route.center, self.ego.position)[0]
        if not 0 <= delta <= 60:
            raise ContractError('stop target must be within 60m ahead')
        self.stop_pose, self.stop_reasons, self.resume_mode = pose.copy(), set(reasons), resume
        self.revision += 1
        self._candidate_cache = None
        return self._boundary()

    def clear_stop_reason(self, reason):
        if reason.startswith(('signal:', 'sign:')):
            raise ContractError('map stop reasons are released by current map state only')
        self.stop_reasons.discard(reason)
        self.revision += 1
        self._candidate_cache = None
        return self._boundary()

    def _signals(self):
        """Only CURRENT dynamic map state; missing known signal means unknown/stop."""
        current = {}
        controlled = control_lane_ids(self._scenario, self.route)
        if self.frame < len(self._scenario.dynamic_map_states):
            for light in self._scenario.dynamic_map_states[self.frame].lane_states:
                if int(light.lane) in controlled:
                    point = np.array([light.stop_point.x, light.stop_point.y])
                    if int(light.lane) not in self.route.lane_ids:
                        _, near, tangent = project(self.route.center, point)
                        # Do not clamp a downstream/intersection stop line onto
                        # an earlier mapped endpoint and call it the same target.
                        if np.linalg.norm(point-near)>1.:
                            continue
                    current[int(light.lane)] = light
                    self.known_signals[int(light.lane)] = point
        self.known_signals = {lane: point for lane, point in self.known_signals.items()
                              if lane in controlled}
        return current

    def _map_stops(self):
        current = self._signals()
        e = self.ego
        s = project(self.route.center, e.position)[0]
        stops = []
        for lane_id, point in self.known_signals.items():
            light = current.get(lane_id)
            # ARROW_GO=3 / GO=6. Caution, flashing and missing signals fail closed.
            blocked = light is None or int(light.state) not in (3, 6)
            reason = 'signal:' + str(lane_id)
            if not blocked:
                self.stop_reasons.discard(reason)
            ds = project(self.route.center, point)[0]-s-e.length/2-self.settings['stop_line_margin_m']
            if blocked and ds >= -self.settings['stop_position_tolerance_m']:
                stops.append((ds, point, reason))
                if self.command.draft.maneuver == Maneuver.STOP:
                    target_s = project(self.route.center, self.command.draft.target_pose_world[:2])[0]
                    stop_s = project(self.route.center, point)[0]-e.length/2-self.settings['stop_line_margin_m']
                    if abs(stop_s-target_s) <= self.settings['stop_position_tolerance_m']:
                        self.stop_reasons.add(reason)
        for f in self._scenario.map_features:
            if (f.HasField('stop_sign') and int(f.id) not in self.stop_sign_served
                    and set(f.stop_sign.lane).intersection(
                        control_lane_ids(self._scenario, self.route, f.stop_sign.lane))):
                point = np.array([f.stop_sign.position.x, f.stop_sign.position.y])
                ds = project(self.route.center, point)[0]-s-e.length/2-self.settings['stop_line_margin_m']
                if ds >= -self.settings['stop_position_tolerance_m']:
                    stops.append((ds, point, 'sign:'+str(f.id)))
        return sorted(stops, key=lambda row: (row[0], row[2]))

    def _stop_candidate_pose(self):
        if self.command.draft.maneuver == Maneuver.STOP:
            return self.command.draft.target_pose_world, None
        stops = self._map_stops()
        if self.settings.get('stop_goal_binding')=='nearest_relevant_v2':
            # Select tasks within the existing mission. Keep _map_stops itself
            # unchanged: red/sign boundaries still constrain every trajectory.
            stops=[row for row in stops if project(self.route.center,row[1])[0]
                   -self.ego.length/2-self.settings['stop_line_margin_m']<=self.route.goal_s]
        if stops and stops[0][0] <= 60:
            distance, point, reason = stops[0]
            s, _, _ = project(self.route.center, point)
            xy = sample(self.route.center, max(0., s-self.ego.length/2-self.settings['stop_line_margin_m']))
            tangent = project(self.route.center, xy)[2]
            return np.r_[xy, np.arctan2(tangent[1], tangent[0])], reason
        return (self.stop_pose, None) if self.stop_pose is not None else (None, None)

    def _avoid_target(self):
        """Find an object obstructing the current forward path, from all 8 sectors.

        Uses measured poses and constant-velocity projections only. Pedestrians and
        other tracked obstacles are eligible; FOLLOW remains vehicle-only.
        """
        if self.settings.get('obstruction_binding') in ('current_obstruction_v2','current_obstruction_v3'):
            from autonav.environment.five_behavior.obstruction import obstruction_candidates
            ids=obstruction_candidates(self)
            return ids[0] if ids else None
        e = self.ego
        objects = self._objects()
        candidates = []
        ego_s = project(self.route.center, e.position)[0]
        times = np.arange(0., self.settings['prediction_horizon_s']+1e-8,
                          self.settings['prediction_step_s'])
        lookahead = max(60., e.speed*self.settings['prediction_horizon_s']+e.length)
        for ids in surrounding_sectors(e, objects).values():
            for oid in ids:
                o = objects[oid]
                points = o.position+times[:, None]*o.velocity
                distances, nearest, _ = self.route.project_many(points)
                ahead = distances-ego_s-e.speed*times
                intersects = ((np.linalg.norm(points-nearest, axis=1) <= (e.width+o.width)/2+.3)
                              & (ahead >= -(e.length+o.length)/2) & (ahead <= lookahead))
                indices = np.flatnonzero(intersects)
                if len(indices):
                    i = indices[0]
                    candidates.append((times[i], max(0., ahead[i]), oid))
        return min(candidates)[2] if candidates else None

    def _neighbors(self, mode):
        lane_id, lane, lanes = self._lane()
        e = self.ego
        sector_objects = surrounding_sectors(e, self._objects())
        objects = self._objects()
        self.last_sectors = sector_objects
        candidates = []
        self.candidate_errors = {}
        for side, direction in [('left', 'LEFT'), ('right', 'RIGHT')]:
            for neighbor in getattr(lane, side+'_neighbors'):
                target_id = int(neighbor.feature_id)
                try:
                    target_lane = lanes[target_id]
                    # Require a legal dashed boundary along the possible crossing interval.
                    xy = np.array([(p.x,p.y) for p in lane.polyline])
                    index = int(np.argmin(np.linalg.norm(xy-e.position, axis=1)))
                    end = min(len(xy)-1, int(neighbor.self_end_index))
                    if not int(neighbor.self_start_index) <= index <= end:
                        continue
                    bounds = [b for b in getattr(lane, side+'_boundaries')
                              if b.lane_start_index <= index <= b.lane_end_index]
                    if not bounds or any(int(b.boundary_type) != 1 for b in bounds):
                        continue
                    from autonav.environment.five_behavior.boundaries import continuous_dashed_end
                    crossing_end = continuous_dashed_end(
                        getattr(lane, side+'_boundaries'), index, end)
                    remaining = project(xy, xy[crossing_end])[0]-project(xy,e.position)[0]
                    if remaining < max(5., e.speed*self.settings['prediction_horizon_s']):
                        continue
                    if mode == Maneuver.MERGE:
                        if merge_join(lanes, lane_id, target_id, e.position,
                                      self.settings['merge_lookahead_m']) is None:
                            continue  # require a nearby, physically connected join
                    target = mapped_route(self._scenario,e,self.frame,start_lane_id=target_id,
                                          goal_world=self.mission_goal,
                                          connected_endpoints=self.settings.get('mapped_boundary_projection')=='connected_endpoint_v2')
                    # Preserve the route task's destination across lane changes.
                    goal=sample(target.center,target.goal_s)
                    goal_tangent=project(target.center,goal)[2]
                    if not target.contains(goal,np.arctan2(goal_tangent[1],goal_tangent[0]),
                                           e.length,e.width,.1):
                        raise ValueError('TARGET_DESTINATION_OUTSIDE_MAPPED_CORRIDOR')
                    ts, _, tangent = project(target.center,e.position)
                    if abs(wrap(np.arctan2(tangent[1],tangent[0])-e.yaw)) > np.pi/6:
                        continue
                    shared_ids=set(self.route.boundary_ids)&set(target.boundary_ids)
                    shared=[np.array([(p.x,p.y) for p in f.road_line.polyline])
                            for f in self._scenario.map_features
                            if int(f.id) in shared_ids and f.HasField('road_line')
                            and len(f.road_line.polyline)>=2]
                    corridor = LaneChangeCorridor(self.route, target, shared)
                    clearance, progress = 100., min(15., target.speed_limit(e.position))
                    front, rear = [], []
                    eligible = True
                    # Current/constant-velocity projected gap screen; full swept checker
                    # still checks the SAC proposal against every object afterwards.
                    for ids in sector_objects.values():
                        for oid in ids:
                            other=objects[oid]
                            os, nearest, ot = project(target.center,other.position)
                            times=np.arange(0.,self.settings['prediction_horizon_s']+1e-8,
                                            self.settings['prediction_step_s'])
                            predicted=other.position+times[:,None]*other.velocity
                            ps,pn,_=target.project_many(predicted)
                            intersects=np.linalg.norm(pn-predicted,axis=1)<=max(3.,other.width)
                            if not intersects.any():
                                continue
                            delta=os-ts
                            gap=abs(delta)-(e.length+other.length)/2
                            speed=float(np.dot(other.velocity,ot))
                            future_gap=float(np.min(np.abs(ps[intersects]-ts-e.speed*times[intersects])))-(e.length+other.length)/2
                            required=self.settings['minimum_lane_gap_m']+self.settings['lane_gap_time_s']*max(e.speed,speed,0.)
                            if future_gap < required:
                                eligible=False
                            clearance=min(clearance, future_gap/max(e.speed,speed,1.))
                            (front if delta>=0 else rear).append((abs(delta),oid))
                            if delta>=0:
                                progress=min(progress,max(0.,speed)+(max(0.,gap-required)/3.))
                    if eligible:
                        candidates.append(dict(lane_id=target_id,direction=direction,safety=clearance,
                            progress=progress,route=corridor,target=target,
                            front=min(front)[1] if front else None,rear=min(rear)[1] if rear else None))
                except (KeyError, ValueError) as exc:
                    self.candidate_errors[str(target_id)] = str(exc)
        return candidates

    def candidates(self):
        key = (self.token, self.feedback.stage)
        if self._candidate_cache is not None and self._candidate_cache[0] == key:
            return self._candidate_cache[1]
        lane_id, _, _ = self._lane()
        base = replace(self.command.draft,maneuver=Maneuver.KEEP,route_id=self.route.route_id,
            source_lane_id=lane_id,target_lane_id=None,target_agent_id=None,target_pose_world=None,
            direction=Direction.AUTO,time_gap_s=None,minimum_gap_m=None,preferred_front_id=None,
            preferred_rear_id=None,allowed_corridor_id=self.route.route_id+':corridor',
            binding_policy_version='five_behavior_v1', desired_speed_mps=min(10.,self.route.speed_limit(self.ego.position)))
        binding=self.settings.get('obstruction_binding','legacy_v1')
        revised=binding in ('current_obstruction_v2','current_obstruction_v3')
        if revised:base=replace(base,binding_policy_version='five_behavior_obstruction_'+binding.rsplit('_',1)[-1])
        if self.settings.get('experimental_lead_binding'):
            base=replace(base,binding_policy_version=base.binding_policy_version+'+lane_occupancy_trial')
        if self.settings.get('follow_target_order') == 'physical_front_rear_v2':
            base=replace(base,binding_policy_version=base.binding_policy_version+'+physical_follow_order_v2')
        result = {Maneuver.KEEP: (base,self.route,None)}
        lead=self._lead()
        if lead is not None:
            result[Maneuver.FOLLOW]=(replace(base,maneuver=Maneuver.FOLLOW,target_agent_id=lead,
                time_gap_s=1.5,minimum_gap_m=3.),self.route,None)
        pose, reason=self._stop_candidate_pose()
        if pose is not None:
            result[Maneuver.STOP]=(replace(base,maneuver=Maneuver.STOP,target_pose_world=pose,
                desired_speed_mps=0.),self.route,reason)
        if self.feedback.stage not in (Stage.COMMITTED,Stage.HOLD):
            obstruction = self._avoid_target()
            for mode in (Maneuver.MERGE,Maneuver.AVOID):
                # AVOID has a bound target, not unconditioned discretionary passing.
                if mode==Maneuver.AVOID and obstruction is None:
                    continue
                cs=self._neighbors(mode)
                if revised and mode==Maneuver.AVOID:
                    from autonav.environment.five_behavior.obstruction import avoid_has_completion_space
                    other=self._objects()[obstruction]
                    if self.settings.get('avoid_completion') == 'safe_evasion_v2':
                        from autonav.environment.five_behavior.avoid_completion import completion_space
                        cs=[c for c in cs if completion_space(c['target'],self.ego,self.settings['merge_completion_progress_m'])]
                    else:
                        cs=[c for c in cs if avoid_has_completion_space(c['target'],self.ego,other)]
                chosen=choose_avoid(cs,self.settings['avoid_safety_tolerance_s'],self.settings['avoid_progress_tolerance_mps'])
                if chosen:
                    corridor=chosen['route']
                    result[mode]=(replace(base,maneuver=mode,target_lane_id=chosen['lane_id'],
                        target_agent_id=obstruction if mode==Maneuver.AVOID else None,
                        direction=Direction(chosen['direction']),preferred_front_id=chosen['front'],
                        preferred_rear_id=chosen['rear'],route_id=corridor.route_id,
                        allowed_corridor_id=corridor.route_id+':corridor'),corridor,chosen['target'])
            nearest_stop=self.settings.get('stop_goal_binding')=='nearest_relevant_v2'
            if (obstruction is not None and Maneuver.AVOID not in result
                    and (Maneuver.STOP not in result or
                         (nearest_stop and self.command.draft.maneuver!=Maneuver.STOP
                          and self.stop_pose is None))):
                from autonav.environment.five_behavior.obstruction import moving_follow_target
                # Both directions blocked: expose a stopping target instead of an
                # invalid lateral command. A learned policy still supplies the path.
                other = self._objects()[obstruction]
                s = project(self.route.center, self.ego.position)[0]
                os = project(self.route.center, other.position)[0]
                goal = max(s, min(s+60., os-(self.ego.length+other.length)/2-3.))
                xy = sample(self.route.center, goal)
                yaw = np.arctan2(*project(self.route.center, xy)[2][::-1])
                pose = np.r_[xy, yaw]
                # A rear collision forecast is still checked by the safety checker,
                # but cannot define a fixed stop goal in front of that rear car.
                # Otherwise max(s, ...) puts the goal at the moving ego's position.
                if ((binding!='current_obstruction_v3' or os>s)
                        and not (revised and moving_follow_target(self,obstruction,result))
                        and self.route.contains(xy, yaw, self.ego.length, self.ego.width)):
                    # Compare before acceptance; never move an active target.
                    # A queue STOP does not service a signal/sign farther ahead.
                    existing=result.get(Maneuver.STOP)
                    in_mission=not nearest_stop or goal<=self.route.goal_s
                    closer=(existing is None or goal<project(self.route.center,existing[0].target_pose_world[:2])[0])
                    if in_mission and closer:
                        result[Maneuver.STOP] = (replace(base, maneuver=Maneuver.STOP,
                            target_pose_world=pose, desired_speed_mps=0.), self.route, 'traffic')
        self._candidate_cache=(key,result)
        return result

    def _candidate_token(self,mode):
        return f'{self.token.episode_uid}:{self.tick}:{self.revision}:{mode.value}'

    def select(self, mode, token):
        """Index/name → immutable candidate. Exposes exactly five PPO action indices."""
        self._require(token)
        mode = list(Maneuver)[mode] if isinstance(mode,int) and 0 <= mode < 5 else Maneuver(mode)
        choices=self.candidates()
        if mode not in choices:
            raise ContractError('masked behavior: '+mode.value)
        boundary = self._boundary()
        if boundary.ppo_observation is None:
            raise ContractError('not a behavior decision boundary')
        boundary.ppo_observation.validate_selection(list(Maneuver).index(mode), self._candidate_token(mode))
        return self.submit_behavior(CommandRequest(self._candidate_token(mode),self._candidate_token(mode),
            choices[mode][0],ExecutionRequest.EXECUTE,'five_behavior_supplier_v1'), token)

    def submit_behavior(self,request,token):
        if not isinstance(request, CommandRequest):
            raise ContractError('CommandRequest required')
        fingerprint=to_wire(request)
        if request.request_id in self.ledger:
            old,receipt=self.ledger[request.request_id]
            if old!=fingerprint:
                raise ContractError('DUPLICATE_REQUEST_MISMATCH')
            return receipt,self._boundary()
        self._require(token)
        mode=request.command_draft.maneuver
        choices=self.candidates()
        reason=None
        if request.execution_request != ExecutionRequest.EXECUTE:
            reason=RejectionReason.UNSUPPORTED_MODE
        elif self.feedback.stage==Stage.COMMITTED and to_wire(request.command_draft)!=to_wire(self.command.draft):
            reason=RejectionReason.SWITCH_LOCKED
        elif self.feedback.stage==Stage.HOLD and mode != Maneuver.STOP:
            reason=RejectionReason.SWITCH_LOCKED
        elif self.command.draft.maneuver==Maneuver.STOP and mode!=Maneuver.STOP:
            reason=RejectionReason.SWITCH_LOCKED
        elif self.tick % self.settings['command_interval_ticks'] != 0:
            reason=RejectionReason.INVALID_ACTION
        elif mode not in choices:
            reason=RejectionReason.INVALID_ACTION
        elif (request.candidate_token!=self._candidate_token(mode) or
                to_wire(request.command_draft)!=to_wire(choices[mode][0])):
            reason=RejectionReason.INVALID_ACTION
        self.revision+=1
        if reason is None:
            draft,route,extra=choices[mode]
            if to_wire(draft)==to_wire(self.command.draft):
                self.command=replace(self.command,valid_until_tick=self.tick+10)
            else:
                self._install(draft,route)
                if mode in (Maneuver.MERGE,Maneuver.AVOID):
                    self.target_route=extra
                    self.command_start_s=project(route.center,self.ego.position)[0]
                    self.feedback=replace(self.feedback,stage=Stage.COMMITTED)
                if mode==Maneuver.STOP:
                    self.stop_pose=np.array(draft.target_pose_world)
                    if extra:
                        self.stop_reasons.add(extra)
        receipt=Receipt(request.request_id,reason is None,reason,self.command.command_id,self.revision)
        self.ledger[request.request_id]=(fingerprint,receipt)
        self.feedback=replace(self.feedback,requested_id=request.request_id,accepted=reason is None,
            active_command_id=self.command.command_id,reason=reason.value if reason else None)
        self._candidate_cache=None
        return receipt,self._boundary()

    def _install(self,draft,route):
        old=self.command.draft.maneuver
        self.counter+=1
        self.command=BehaviorCommand(self.counter,draft,self.tick,self.tick+10,3,'five_behavior_supplier_v1')
        self.route=route
        self.old_plan=None
        self.memory=replace(self.memory,errors_valid=False)
        self.failure_streak=0
        self.target_cache=None
        self.target_last_tick=None
        self.target_estimated=False
        self.dwell=0
        self.command_start_tick=self.tick
        self.command_start_s=project(route.center,self.ego.position)[0]
        self.feedback=replace(self.feedback,stage=Stage.EXECUTING,completed=False,
                              active_command_id=self.counter,execute_authorized=True)
        self._refresh_target()
        self.transition_events.append(dict(tick=self.tick,old=old.value,new=draft.maneuver.value,command_id=self.counter))
        self._candidate_cache=None

    def _check(self,trajectory,objects):
        checked=super()._check(trajectory,objects)
        if not checked.valid:
            return checked
        # A red/unknown signal is a hard stop boundary for ALL modes.
        stops=self._map_stops()
        limits=[project(self.route.center,p)[0]-self.settings['stop_line_margin_m'] for _,p,_ in stops]
        if self.command.draft.maneuver==Maneuver.STOP:
            limits.append(project(self.route.center,self.command.draft.target_pose_world[:2])[0]
                          + self.ego.length/2+self.settings['stop_position_tolerance_m'])
        if limits:
            times=np.arange(self.tick*DT,trajectory.end+1e-8,.02)
            points=trajectory.evaluate(times)
            # Use the same pose as collision/road checks and PD. At future
            # rest, retain the last valid trajectory heading instead of
            # rotating the stopped footprint back to the current ego yaw.
            yaws=trajectory.yaws(times)
            corners=np.array([box(p,y,self.ego.length,self.ego.width) for p,y in zip(points,yaws)])
            distances=self.route.project_many(corners.reshape(-1,2))[0]
            if np.max(distances)>min(limits)+1e-6:
                front=distances.reshape(-1,4).max(axis=1)
                i=int(np.flatnonzero(front>min(limits)+1e-6)[0])
                return CheckResult(False,'COMMAND_VIOLATION',first_failure=dict(
                    constraint='reference_stop_boundary',trajectory_time_s=float(times[i]),
                    time_from_now_s=float(times[i]-self.tick*DT),
                    measured_value=float(front[i]),limit_value=float(min(limits)),unit='route_m'))
            # Check the actual PD rollout as well as the geometric reference.
            virtual,memory=self.ego,self.memory
            for tick in range(self.tick,int(round(trajectory.end/DT))):
                control,memory=pd_control(trajectory,virtual,memory,tick,Source.NEW,
                                          longitudinal_kp=self.longitudinal_kp)
                for dt in np.arange(.02,DT+1e-8,.02):
                    pose=advance(virtual,control.acceleration_mps2,control.curvature_per_m,float(dt))
                    front=max(self.route.project_many(box(pose.position,pose.yaw,pose.length,pose.width))[0])
                    if front>min(limits)+1e-6:
                        return CheckResult(False,'COMMAND_VIOLATION',first_failure=dict(
                            constraint='virtual_pd_stop_boundary',trajectory_time_s=float(tick*DT+dt),
                            time_from_now_s=float((tick-self.tick)*DT+dt),
                            measured_value=float(front),limit_value=float(min(limits)),unit='route_m'))
                virtual=advance(virtual,control.acceleration_mps2,control.curvature_per_m)
        return checked

    def _advance(self,*args,**kwargs):
        if self.settings.get('experimental_traffic'):
            from autonav.environment.five_behavior.reactive_rear import maybe_attach
            maybe_attach(self)
        # Preserve the signal state governing this executed tick; reading the next
        # log frame before applying control would leak future information.
        self._active_stop_lines=[(project(self.route.center,p)[0],reason)
                                 for _,p,reason in self._map_stops()]
        return super()._advance(*args,**kwargs)

    def _actual_failure(self):
        failure=super()._actual_failure()
        if failure is not None:
            return failure
        e=self.ego
        front=max(self.route.project_many(box(e.position,e.yaw,e.length,e.width))[0])
        for limit,reason in self._active_stop_lines:
            if front>limit+1e-6:
                event='SIGNAL_VIOLATION' if reason.startswith('signal:') else 'STOP_SIGN_VIOLATION'
                self._actual_events+=(event,)
                return TerminalReason.TASK_LOST
        return None

    def _after_physics(self,executed):
        self.completion_event=False
        self._candidate_cache=None
        if self.terminal_reason==TerminalReason.ROUTE_GOAL and executed.draft.maneuver in (Maneuver.STOP,Maneuver.MERGE,Maneuver.AVOID):
            self.goal_satisfied=False
            self.terminal_reason=TerminalReason.TASK_LOST
            self._actual_events+=('INCOMPLETE_MANEUVER_AT_GOAL',)
            self.feedback=replace(self.feedback,stage=Stage.FAILED,completed=False,
                                  reason='INCOMPLETE_MANEUVER_AT_GOAL')
        if self.terminated or self.truncated:
            return
        mode=executed.draft.maneuver
        if mode == Maneuver.STOP:
            over = project(self.route.center, self.ego.position)[0] - project(
                self.route.center, executed.draft.target_pose_world[:2])[0]
            if over > self.settings['stop_position_tolerance_m']:
                self.terminated = True
                self.terminal_reason = TerminalReason.TASK_LOST
                self._actual_events += ('STOP_OVERSHOOT',)
                self.feedback = replace(self.feedback, stage=Stage.FAILED, reason='STOP_OVERSHOOT')
                return
        if mode==Maneuver.STOP:
            self._map_stops()  # current signal may release its reason
            distance=np.linalg.norm(self.ego.position-executed.draft.target_pose_world[:2])
            stopped=(distance<=self.settings['stop_position_tolerance_m']
                     and self.ego.speed<=self.settings['stop_speed_tolerance_mps'])
            self.dwell=self.dwell+1 if stopped else 0
            if self.dwell>=self.settings['completion_dwell_ticks']:
                self.feedback=replace(self.feedback,stage=Stage.HOLD,source=Source.HOLD,completed=True)
                for reason in list(self.stop_reasons):
                    if reason.startswith('sign:'):
                        self.stop_sign_served.add(int(reason.split(':')[1]))
                        self.stop_reasons.remove(reason)
                # Re-evaluate all current causes: green alone never means free space.
                lead=self._lead()
                clear=True
                if lead is not None:
                    other=self._objects()[lead]
                    gap=project(self.route.center,other.position)[0]-project(self.route.center,self.ego.position)[0]-(self.ego.length+other.length)/2
                    clear=gap>3.+1.5*max(self.ego.speed,min(other.speed,10.))
                    # A distant stationary vehicle can become the new lead
                    # after the original queue moves away. Its zero speed alone
                    # must not keep an already completed traffic STOP locked.
                    release_by_clearance = bool(self.settings.get('experimental_stop_release'))
                    if self.settings.get('experimental_stop_release',{}).get('model')=='available_progress_v2':
                        from autonav.environment.five_behavior.obstruction import traffic_stop_has_new_progress
                        clear=clear and traffic_stop_has_new_progress(gap,other.speed,self.settings)
                    if clear and (other.speed>self.settings['stop_speed_tolerance_mps'] or release_by_clearance):
                        self.stop_reasons.discard('traffic')
                elif self._avoid_target() is None:
                    self.stop_reasons.discard('traffic')
                else:
                    clear=False
                if not self.stop_reasons and clear and not any(d<=1. for d,_,_ in self._map_stops()):
                    self.stop_pose=None
                    choices=self.candidates()
                    resume=Maneuver.FOLLOW if self.resume_mode==Maneuver.FOLLOW and lead is not None else Maneuver.KEEP
                    self._install(choices[resume][0],self.route)
        elif mode in (Maneuver.MERGE,Maneuver.AVOID):
            if self.tick-self.command_start_tick >= self.settings['maneuver_timeout_ticks']:
                self.terminated=True
                self.terminal_reason=TerminalReason.TASK_LOST
                self._actual_events+=('MANEUVER_TIMEOUT',)
                self.feedback=replace(self.feedback,stage=Stage.FAILED,reason='MANEUVER_TIMEOUT')
                return
            target=self.target_route
            s,_,tangent=project(target.center,self.ego.position)
            in_target=target.contains(self.ego.position,self.ego.yaw,self.ego.length,self.ego.width,.1)
            aligned=abs(wrap(self.ego.yaw-np.arctan2(tangent[1],tangent[0])))<=np.radians(self.settings['completion_heading_deg'])
            passed=True
            if mode==Maneuver.AVOID:
                other=self._objects().get(executed.draft.target_agent_id)
                passed=other is not None and s-project(target.center,other.position)[0]>(self.ego.length+other.length)/2
                if self.settings.get('avoid_completion') == 'safe_evasion_v2':
                    from autonav.environment.five_behavior.avoid_completion import obstruction_cleared
                    passed=obstruction_cleared(self,target,executed.draft.target_agent_id)
            done=in_target and aligned and passed and s-self.command_start_s>=self.settings['merge_completion_progress_m']
            self.dwell=self.dwell+1 if done else 0
            self.feedback=replace(self.feedback,stage=Stage.COMMITTED)
            if self.dwell>=self.settings['completion_dwell_ticks']:
                key=(mode.value,executed.draft.target_lane_id if mode==Maneuver.MERGE else executed.draft.target_agent_id)
                self.completion_event=key not in self.completed_keys
                self.completed_keys.add(key)
                self.route=target
                self.source_route=target
                self._candidate_cache=None
                # Do not send a new lateral command during the completed maneuver.
                self.feedback=replace(self.feedback,stage=Stage.COMPLETED,completed=True)
                keep=replace(executed.draft,maneuver=Maneuver.KEEP,route_id=target.route_id,
                    source_lane_id=target.lane_ids[0],target_lane_id=None,target_agent_id=None,
                    direction=Direction.AUTO,preferred_front_id=None,preferred_rear_id=None,
                    allowed_corridor_id=target.route_id+':corridor')
                self._install(keep,target)
                self.feedback=replace(self.feedback,completed=True)

    def _boundary(self):
        base=super()._boundary()
        if not self._initialized or base.terminated or base.truncated:
            return base
        from autonav.environment.five_behavior.observation import extend_observation, ppo_observation
        core=extend_observation(self,base.sac_observation)
        forced=self.feedback.stage==Stage.HOLD
        needs_ppo=(not forced and self.feedback.stage!=Stage.COMMITTED
                   and self.command.draft.maneuver!=Maneuver.STOP
                   and self.tick%self.settings['command_interval_ticks']==0)
        return replace(base,sac_observation=core,needs_sac_action=not forced,
                       needs_ppo_action=needs_ppo,ppo_observation=ppo_observation(self,core) if needs_ppo else None)

    def step_forced(self,token):
        self._require(token)
        if self.feedback.stage!=Stage.HOLD:
            raise ContractError('forced control requires STOP HOLD')
        control,memory=emergency(self.ego,self.memory,self.tick)
        control=replace(control,source=Source.HOLD,limit_override_reason=None)
        return self._advance(None,CheckResult(True,'HOLD'),control,memory)

    def step_waypoints(self,proposal,token):
        self._require(token)
        if self.feedback.stage==Stage.HOLD:
            raise ContractError('HOLD must advance through step_forced, without a SAC proposal')
        return super().step_waypoints(proposal,token)
