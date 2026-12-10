"""Bounded Waymax IDM rear protocols, with an opt-in multi-lane comparison.

Background route geometry uses its logged path. Ego inputs never receive future
traffic states. The ego-hidden control removes ego only from IDM perception.
"""
import hashlib
import inspect
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from waymax import config, datatypes, dynamics, env
from waymax.agents.waypoint_following_agent import IDMRoutePolicy
from waymax.env.planning_agent_environment import _initialized_overlap
from autonav.contracts.planning import Maneuver, DT
from autonav.scenarios.road_geometry import box, overlaps, project, wrap
from autonav.planning.traffic_projection import traffic_station
from autonav.environment.five_behavior.rear_physics import bounded_rear_speed


class BoundedRearIDM(IDMRoutePolicy):
    def __init__(self, actor_id, desired_speed, ego_visible=True):
        super().__init__(is_controlled_func=lambda s: (s.object_metadata.ids == actor_id)
                         & ~s.object_metadata.is_sdc,
                         desired_vel=max(.1, desired_speed), min_spacing=2.,
                         safe_time_headway=2., max_accel=2., max_decel=4.,
                         max_lookahead=30, lookahead_from_current_position=False,
                         additional_lookahead_points=10, additional_lookahead_distance=np.float32(10.),
                         invalidate_on_end=True)
        self.ego_visible = ego_visible

    def update_speed(self, state, dt=DT):
        current = state.current_sim_trajectory
        perceived = current
        if not self.ego_visible:
            perceived = current.replace(valid=current.valid & ~state.object_metadata.is_sdc[..., None])
        speed = current.speed[..., 0]
        accel = self._get_accel(state.log_trajectory, current.xyz[..., 0, :], speed, perceived)
        previous = datatypes.dynamic_slice(state.sim_trajectory, jnp.maximum(0, state.timestep-1), 1, axis=-1)
        previous_a = jnp.where(previous.valid[..., 0], (speed-previous.speed[..., 0])/dt, 0.)
        # IDM max_decel is comfort, not a hard physical limit. Bound both.
        # Preserve the actual historical anchor at log-to-controller handoff.
        new_speed,_ = bounded_rear_speed(speed, previous_a, accel, dt)
        return new_speed, current.valid[..., 0]


class ReactiveRearEnvironment(env.PlanningAgentEnvironment):
    """Preserve the selected actor's declared route-end invalidation.

    Waymax StateDynamics retains current validity for controlled objects, even
    when IDM returns an invalid update with sentinel coordinates. Apply that
    validity to this actor only; otherwise a route-end becomes a valid car at
    (-1, -1). This implements invalidate_on_end, without extrapolating a route.
    """
    def step(self, state, action, rng=None):
        result = super().step(state, action, rng)
        current = result.current_sim_trajectory
        valid = current.valid
        for actor in self._sim_agent_actors:
            update = actor.update_trajectory(state)
            selected = actor.is_controlled_func(state)[..., None]
            valid = jnp.where(selected, valid & update.valid, valid)
        trajectory = datatypes.update_by_slice_in_dim(
            inputs=result.sim_trajectory, updates=current.replace(valid=valid),
            inputs_start_idx=result.timestep, updates_start_idx=0,
            slice_size=1, axis=-1)
        return result.replace(sim_trajectory=trajectory)


def validate_trial(trial):
    if not trial:
        return
    if (set(trial) not in ({'status', 'model', 'ego_visible'},
                          {'status', 'model', 'ego_visible', 'selection_scope'})
            or type(trial['ego_visible']) is not bool):
        raise ValueError('reactive rear requires an explicit versioned configuration')
    comparison = (trial['status']=='COMPARISON_ONLY_NOT_ADOPTED'
                  and trial['model']=='bounded_rear_idm_v1')
    learning = (trial['status']=='USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT'
                and trial['model'] in ('bounded_command_rear_idm_v2','mapped_command_rear_idm_v3')
                and trial['ego_visible'])
    mapped = (trial['status']=='COMPARISON_ONLY_NOT_ADOPTED'
              and trial['model']=='mapped_command_rear_idm_v3' and trial['ego_visible'])
    if 'selection_scope' in trial and not (mapped and
            trial['selection_scope']=='retain_rears_per_command_lane'):
        raise ValueError('multi-lane rear scope is mapped comparison only; training is not approved')
    if not (comparison or learning or mapped):
        raise ValueError('unsupported reactive rear protocol/status/visibility')


def select_rear(e):
    route = e._reactive_route
    ego_s = traffic_station(route.center, e.ego.position)[0]
    types = {int(t.id): int(t.object_type) for t in e._scenario.tracks}
    choices = []
    for oid, other in e._objects().items():
        s = traffic_station(route.center, other.position)[0]
        tangent = project(route.center, other.position)[2]
        if (types.get(oid) == 1 and s < ego_s
                and route.contains(other.position, other.yaw, other.length, other.width)
                and abs(wrap(other.yaw-np.arctan2(tangent[1], tangent[0]))) < np.pi/6):
            choices.append((ego_s-s, oid))
    if not choices:
        return None, route
    return min(choices)[1], route


def attach(e, seed):
    trial = e.settings.get('experimental_traffic', {})
    if not trial:
        return
    e._reactive_records = {}
    e._reactive_selected_lanes = set()
    if trial['model'] in ('bounded_command_rear_idm_v2','mapped_command_rear_idm_v3'):
        # At reset the experiment has not accepted its initial command yet.
        # Do not select a rear from a hypothetical AVOID candidate for KEEP.
        e._reactive_route=None
        e.traffic_experiment=dict(trial,selected_actor_id=None,state='WAITING_FOR_OBSERVED_REAR')
        return
    candidate = e.candidates().get(Maneuver.AVOID)
    if candidate is None:
        raise ValueError('reactive diagnostic requires an initial AVOID target lane')
    e._reactive_route = candidate[2]
    e.traffic_experiment = dict(trial, selected_actor_id=None, state='WAITING_FOR_OBSERVED_REAR')
    maybe_attach(e)


def maybe_attach(e, *, command_mode=None, command_route=None):
    if (command_mode is None)!=(command_route is None):
        raise ValueError('explicit accepted command mode and route are required together')
    if not getattr(e,'traffic_experiment',None):
        return
    trial = e.settings['experimental_traffic']
    multiple = trial.get('selection_scope')=='retain_rears_per_command_lane'
    if not multiple and e.traffic_experiment['selected_actor_id'] is not None:
        return
    mode=e.command.draft.maneuver if command_mode is None else command_mode
    if trial['model'] in ('bounded_command_rear_idm_v2','mapped_command_rear_idm_v3'):
        e._reactive_route=(command_route if command_route is not None else
                          e.target_route if mode in (Maneuver.MERGE,Maneuver.AVOID) else e.route)
    lane_key=tuple(sorted(e._reactive_route.lane_ids)) if multiple else None
    if multiple and lane_key in e._reactive_selected_lanes:
        return
    oid, route = select_rear(e)
    if oid is None:
        return
    if multiple:
        e._reactive_selected_lanes.add(lane_key)
        if oid in e._reactive_records:
            return
    ids = np.asarray(e._state.object_metadata.ids)
    index = int(np.flatnonzero(ids == oid)[0])
    if bool(np.asarray(_initialized_overlap(e._state.log_trajectory))[index]):
        raise ValueError('selected rear excluded by Waymax initialized-overlap mask')
    geometry={}
    if trial['model']=='mapped_command_rear_idm_v3':
        from autonav.environment.five_behavior.mapped_rear import MappedRearIDM, continued_path
        path,geometry=continued_path(e._scenario,oid,e._objects()[oid],route)
        if path is None:
            # Only a verified all-zero-motion recording returns this sentinel.
            # Leave runtime and recorded actor intact; do not claim active IDM.
            e._reactive_route,e._reactive_index=route,index
            record=dict(trial,selected_actor_id=oid,
                state='STATIONARY_LOG_RETAINED',activation_tick=e.tick,
                selection_command=mode.value,
                target_lane_ids=list(route.lane_ids),mapped_geometry=geometry,
                desired_speed_mps=0.,route_semantics='STATIONARY_RECORDED_GEOMETRY',
                actor_validity_semantics='original_log_validity',
                invalidation_on_route_end=False,signal_controller=False)
            _record_attachment(e,record,route,index,multiple)
            return
        actor=MappedRearIDM(oid,e._objects()[oid].speed,path,route)
    else:
        actor = BoundedRearIDM(oid, e._objects()[oid].speed, trial['ego_visible'])
    actors=(list(e._runtime._sim_agent_actors) if multiple and e._reactive_records
            and any(r['report']['state']=='ACTIVE' for r in e._reactive_records.values()) else [])
    actors.append(actor)
    runtime = ReactiveRearEnvironment(
        dynamics.InvertibleBicycleModel(dt=DT, max_accel=6., max_steering=.3, normalize_actions=False),
        config.EnvironmentConfig(max_num_objects=len(ids), init_steps=e.start_frame+1,
                                 controlled_object=config.ObjectType.SDC, compute_reward=False),
        sim_agent_actors=actors, sim_agent_params=[None]*len(actors))
    # Separate runtime: never pollute the base log-replay shape/start cache.
    before = e._state.current_sim_trajectory
    # Keep ALL previous simulated frames and current time. A late observation
    # must never reset ego or rewrite its earlier actions with logged states.
    # These background policies are stateless; preserve the complete trajectory.
    state = e._state.replace(sim_agent_actor_states=[None]*len(actors))
    for old, new in zip(jax.tree_util.tree_leaves(before), jax.tree_util.tree_leaves(state.current_sim_trajectory)):
        np.testing.assert_array_equal(old, new)
    e._runtime, e._step, e._state = runtime, jax.jit(runtime.step), state
    e._reactive_route, e._reactive_index = route, index
    record = dict(trial, selected_actor_id=oid, state='ACTIVE', activation_tick=e.tick,
        selection=('first_observed_nearest_vehicle_fully_in_accepted_command_lane'
                   if trial['model'] in ('bounded_command_rear_idm_v2','mapped_command_rear_idm_v3')
                   else 'first_observed_nearest_vehicle_fully_in_initial_AVOID_target_lane'),
        selection_command=mode.value,
        target_lane_ids=list(route.lane_ids), desired_speed_mps=actor.desired_vel,
        min_spacing_m=2., time_headway_s=2., comfort_deceleration_mps2=4.,
        hard_acceleration_bounds_mps2=[-6., 2.], jerk_bound_mps3=20.,
        route_semantics=('BACKGROUND_LOG_PREFIX_CONNECTED_MAP_CURRENT_LEAD_V3' if geometry
                         else 'BACKGROUND_LOGGED_GEOMETRY_NOT_EGO_OBSERVATION'),
        mapped_geometry=geometry,
        invalidation_on_route_end=True, actor_validity_semantics='propagate_idm_route_end_v1',
        signal_controller=False,
        waymax_sources={Path(inspect.getfile(c)).name: hashlib.sha256(Path(inspect.getfile(c)).read_bytes()).hexdigest()
                        for c in (IDMRoutePolicy, env.PlanningAgentEnvironment)})
    _record_attachment(e,record,route,index,multiple)


def _record_attachment(e,record,route,index,multiple):
    if not multiple:
        e.traffic_experiment=record
        return
    e._reactive_records[record['selected_actor_id']]=dict(report=record,route=route,index=index)
    records=list(e._reactive_records.values())
    # Keep the original primary fields for old consumers; expose every actor.
    e.traffic_experiment=dict(records[0]['report'],
        actors=[r['report'] for r in records],
        selected_actor_ids=list(e._reactive_records))
    e._reactive_route,e._reactive_index=records[0]['route'],records[0]['index']


def snapshot(e):
    """Actual selected actor and all collision partners, not its prediction."""
    if not getattr(e, 'traffic_experiment', None):
        return None
    if e.traffic_experiment['selected_actor_id'] is None:
        return dict(tick=e.tick, state='WAITING_FOR_OBSERVED_REAR', selected_actor_id=None)
    records=getattr(e,'_reactive_records',{})
    if records:
        actors=[_actor_snapshot(e,oid,r['index'],r['route'],list(records))
                for oid,r in records.items()]
        return dict(actors[0],actors=actors,selected_actor_ids=list(records))
    return _actor_snapshot(e,e.traffic_experiment['selected_actor_id'],
                           e._reactive_index,e._reactive_route,
                           [e.traffic_experiment['selected_actor_id']])


def _actor_snapshot(e,oid,i,route,controlled_ids):
    f=e.frame
    t=e._host_trajectory
    if not bool(t.valid[i, f]):
        return dict(tick=e.tick, valid=False, selected_actor_id=oid)
    rear = e._objects()[oid]
    objects = e._objects(); objects[int(e._state.object_metadata.ids[e.ego_index])] = e.ego
    shape = box(rear.position, rear.yaw, rear.length, rear.width)
    contacts = [int(other_id) for other_id, other in objects.items() if other_id != oid
                and overlaps(shape, box(other.position, other.yaw, other.length, other.width))]
    previous_speed = float(np.hypot(t.vel_x[i, max(0, f-1)], t.vel_y[i, max(0, f-1)]))
    before_previous = float(np.hypot(t.vel_x[i, max(0, f-2)], t.vel_y[i, max(0, f-2)]))
    accel = (rear.speed-previous_speed)/DT
    log = e._state.log_trajectory
    log_xy = np.array([log.x[i, f], log.y[i, f]], float)
    displacement = rear.position-np.array([t.x[i, max(0, f-1)], t.y[i, max(0, f-1)]])
    prior_velocity=np.array([t.vel_x[i,max(0,f-1)],t.vel_y[i,max(0,f-1)]])
    selected=datatypes.dynamic_slice(e._state.current_sim_trajectory,i,1,axis=0)
    others=np.asarray(t.valid[:,f],bool).copy();others[np.isin(np.asarray(e._state.object_metadata.ids),controlled_ids)]=False;others[e.ego_index]=False
    other_error=np.hypot(np.asarray(t.x[:,f])-np.asarray(log.x[:,f]),np.asarray(t.y[:,f])-np.asarray(log.y[:,f]))
    previous_front=traffic_station(route.center,np.array([t.x[i,max(0,f-1)],t.y[i,max(0,f-1)]]))[0]+rear.length/2
    current_front=traffic_station(route.center,rear.position)[0]+rear.length/2
    controls=[]
    if 0<=f-1<len(e._scenario.dynamic_map_states):
        for light in e._scenario.dynamic_map_states[f-1].lane_states:
            if int(light.lane) in route.lane_ids:
                station=traffic_station(route.center,np.array([light.stop_point.x,light.stop_point.y]))[0]
                controls.append(dict(lane_id=int(light.lane),state=int(light.state),
                    crossed=bool(previous_front<station<=current_front)))
    stop_signs=[int(feature.id) for feature in e._scenario.map_features
                if feature.HasField('stop_sign') and set(feature.stop_sign.lane)&set(route.lane_ids)]
    return dict(tick=e.tick, valid=True, selected_actor_id=oid, position=rear.position.tolist(),
        yaw=rear.yaw,length=rear.length,width=rear.width,velocity=rear.velocity.tolist(),
        speed_mps=rear.speed, acceleration_mps2=accel,
        vector_acceleration_mps2=float(np.linalg.norm(rear.velocity-prior_velocity)/DT),
        jerk_mps3=(accel-(previous_speed-before_previous)/DT)/DT,
        displacement_speed_mps=float(np.linalg.norm(displacement)/DT),
        log_speed_mps=float(np.hypot(log.vel_x[i, f], log.vel_y[i, f])),
        deviation_from_log_m=float(np.linalg.norm(rear.position-log_xy)),
        collision_partner_ids=contacts, ego_id=int(e._state.object_metadata.ids[e.ego_index]),
        waymax_offroad=bool(np.asarray(e._offroad(selected,e._state.roadgraph_points))[0]),
        unchanged_log_actor_max_position_error_m=float(other_error[others].max()) if others.any() else 0.,
        current_route_signal_controls=controls,route_stop_sign_ids=stop_signs,
        signal_audit_scope='PREVIOUS_FRAME_SIGNAL_ON_INITIAL_TARGET_LANE_IDS_ONLY',
        contained_in_initial_target_route=bool(route.contains(rear.position,rear.yaw,rear.length,rear.width)),
        speed_limit_mps=float(route.speed_limit(rear.position)))
