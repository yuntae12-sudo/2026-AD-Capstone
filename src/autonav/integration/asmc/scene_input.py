"""Current simulated observations for the staged ASMC input boundary.

No log-future prediction, type-based motion classification or nominal vehicle
dimensions. WOMD boxes are the simulation's authoritative current geometry;
this adapter does not change ASMC's production perception converter.
"""
import numpy as np
from autonav.contracts.planning import DT
from autonav.scenarios.road_geometry import box


def _id(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError('integer source ID required')
    value = int(value)
    if not 0 <= value <= 2**31-1:
        raise ValueError('source ID outside native signed-int range')
    return value


def _state(state):
    p, v = np.asarray(state.position), np.asarray(state.velocity)
    if p.shape != (2,) or v.shape != (2,):
        raise ValueError('world XY and velocity vectors required')
    values = [*p, *v, state.yaw, state.length, state.width]
    if not np.isfinite(values).all() or min(state.length, state.width) <= 0:
        raise ValueError('invalid current state or vehicle geometry')
    return dict(x=float(p[0]), y=float(p[1]), yaw=float(state.yaw),
                vx=float(v[0]), vy=float(v[1]), speed=float(np.linalg.norm(v)),
                length=float(state.length), width=float(state.width))


def simulated_object(source_id, state, source_type, vertical=None):
    """Native VEHICLE=1, PEDESTRIAN=2; cyclist/other retain UNKNOWN=0.

    MotionState remains UNKNOWN: velocity alone is not tracker-confirmed
    motion semantics. Preserve the original WOMD category independently.
    """
    result = _state(state)
    if (isinstance(source_type, bool) or not isinstance(source_type, (int,np.integer))
            or not 0 <= int(source_type) <= 4):
        raise ValueError('valid WOMD object category required')
    native_type = {1: 1, 2: 2}.get(int(source_type), 0)
    result.update(id=_id(source_id), type=native_type,
                  source_object_type=int(source_type), motion_state=0,
                  velocity_unavailable=False, accel=0., acceleration_valid=False,
                  classification={1:'vehicle', 2:'pedestrian', 3:'cyclist'}.get(int(source_type),'unknown'))
    corners = box(state.position, state.yaw, state.length, state.width)
    if vertical is None:
        low = high = 0.; z_valid = False
    else:
        z, height = map(float, vertical)
        if not np.isfinite([z,height]).all() or height <= 0:
            raise ValueError('invalid observed vertical geometry')
        low, high, z_valid = z-height/2, z+height/2, True
    result.update(corners=np.r_[np.c_[corners,np.full(4,low)],
                                np.c_[corners,np.full(4,high)]].tolist(),
                  geometry_valid=True, z_valid=z_valid,
                  geometry_source='CURRENT_SIMULATED_WOMD_BOX')
    return result


def signal_snapshot(current, known_points, *, stamp):
    """Only current lane states; absent known signals remain UNKNOWN.

    Native state values: UNKNOWN0 RED1 YELLOW2 GREEN3. Flashing modes have no
    equivalent, so preserve their source code and expose UNKNOWN, never GO.
    """
    if not np.isfinite(stamp) or stamp < 0:
        raise ValueError('finite nonnegative model time required')
    result = []
    for lane in sorted(set(current) | set(known_points)):
        if isinstance(lane,bool) or not isinstance(lane,(int,np.integer)) or lane < 0:
            raise ValueError('nonnegative integer lane ID required')
        lane_id = int(lane); light = current.get(lane)
        if light is not None:
            if int(light.lane) != lane_id:
                raise ValueError('signal lane identity mismatch')
            raw = int(light.state)
            point = [float(light.stop_point.x),float(light.stop_point.y)]
        else:
            raw = None; point = np.asarray(known_points[lane],dtype=float).tolist()
        if len(point) != 2 or not np.isfinite(point).all():
            raise ValueError('invalid observed stop-line position')
        result.append(dict(traffic_light_id='womd:lane:'+str(lane_id),
            controlled_lane_id=str(lane_id), source_state=raw,
            state={1:1,4:1,2:2,5:2,3:3,6:3}.get(raw,0),
            received_current=light is not None, source_stamp=stamp if light is not None else None,
            stop_point=point, stop_point_source='CURRENT' if light is not None else 'PREVIOUSLY_OBSERVED'))
    return result


def make_scene_input(ego, objects, object_types, current_signals, known_signal_points,
                     *, tick, vertical_geometry=None):
    if type(tick) is not int or tick < 0:
        raise ValueError('nonnegative model tick required')
    stamp = tick * DT; own = _state(ego)
    acceleration = np.asarray(ego.acceleration,dtype=float)
    if acceleration.shape != (2,) or not np.isfinite(acceleration).all():
        raise ValueError('invalid ego acceleration')
    own.update(stamp=stamp, valid=True, reference_point='BOX_CENTER',
               acceleration_valid=bool(ego.acceleration_valid),
               acceleration=float(acceleration@np.asarray(ego.velocity)/own['speed'])
               if ego.acceleration_valid and own['speed'] > 0 else 0.)
    objects_out = []
    for source_id,state in sorted(objects.items()):
        if source_id not in object_types:
            raise ValueError('source object type metadata missing')
        objects_out.append(simulated_object(source_id,state,object_types[source_id],
            (vertical_geometry or {}).get(source_id)))
    return dict(scope='CURRENT_SIMULATION_INPUT_NOT_NATIVE_DRIVING',
                reference_point='BOX_CENTER',source_stamp=stamp,ego=own,
                objects=objects_out,
                signals=signal_snapshot(current_signals,known_signal_points,stamp=stamp))


def from_environment(environment):
    """Use current simulated actors, including reactive actors; never log poses."""
    current = environment._signals()
    types = {int(t.id):int(t.object_type) for t in environment._scenario.tracks}
    trajectory=environment._host_trajectory
    vertical={}
    for i,ident in enumerate(np.asarray(environment._state.object_metadata.ids)):
        if i!=environment.ego_index and bool(trajectory.valid[i,environment.frame]):
            vertical[int(ident)]=(float(trajectory.z[i,environment.frame]),
                                  float(trajectory.height[i,environment.frame]))
    result=make_scene_input(environment.ego,environment._objects(),types,current,
                            environment.known_signals,tick=environment.tick,
                            vertical_geometry=vertical)
    # Native ROS validation rejects zero timestamps. Use a documented fixed
    # epoch offset, preserving every relative age and the 0.1 s physics clock.
    result['source_stamp']+=1.
    result['ego']['stamp']+=1.
    for signal in result['signals']:
        if signal['source_stamp'] is not None:signal['source_stamp']+=1.
    # The first pose has no previous applied control. Estimate only from two
    # already observed ego headings; later use the actual previous actuator.
    curvature=float(environment.memory.last_kappa)
    if environment.tick==0 and environment.frame>0:
        from autonav.scenarios.road_geometry import wrap
        i,f=environment.ego_index,environment.frame
        speed=result['ego']['speed']
        if speed>.5 and bool(trajectory.valid[i,f-1]):
            curvature=float(wrap(float(trajectory.yaw[i,f])-float(trajectory.yaw[i,f-1]))/DT/speed)
    result['ego']['curvature']=curvature
    result['simulation_epoch_offset_s']=1.
    return result
