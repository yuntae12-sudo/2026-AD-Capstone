"""Read-only external task measurements for a fixed lane-following comparison.

Policy lifecycle, safety acceptance and control remain with each system. These
measurements cannot qualify an unsupported ASMC mission or an independent test.
"""
from dataclasses import asdict
import hashlib
import json
import numpy as np
from autonav.scenarios.road_geometry import box,overlaps,project


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def identity(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


class CommonDrivingTask:
    """Freeze the initial mission and measure physical outcomes for both sides."""
    def __init__(self,e):
        self.route=e.route
        self.route_hash=identity(asdict(e.route))
        self.initial=dict(protocol='common_lane_following_v1',route_sha256=self.route_hash,
            mission_goal_world=plain(e.mission_goal),goal_station_m=float(e.route.goal_s),
            ego=plain(asdict(e.ego)),start_frame=int(e.frame),last_frame=int(e.last_frame),
            maximum_ticks=200,dt_s=.1,pd_longitudinal_kp=float(e.longitudinal_kp),
            experimental_traffic=e.settings.get('experimental_traffic'))

    def measure(self,e,*,mode,stop_constraints=()):
        ego=e.ego
        rectangle=box(ego.position,ego.yaw,ego.length,ego.width)
        contacts=[int(i) for i,o in e._objects().items()
                  if overlaps(rectangle,box(o.position,o.yaw,o.length,o.width))]
        contained=self.route.contains(ego.position,ego.yaw,ego.length,ego.width)
        corridor=not contained and not self.route.coverage_exited(rectangle)
        coverage=not contained and not corridor
        station=project(self.route.center,ego.position)[0]
        goal=bool(station>=self.route.goal_s and contained)
        front=max(self.route.project_many(rectangle)[0])
        violations=[('SIGNAL_VIOLATION' if reason.startswith('signal:') else 'STOP_SIGN_VIOLATION')
                    for point,reason in stop_constraints if front>project(self.route.center,point)[0]+1e-6]
        events=(['DATA_CORRUPTION'] if not e.metrics_valid else [])
        events+=(['COLLISION'] if contacts else [])+(['OFFROAD'] if e.waymax_offroad else [])
        events+=(['CORRIDOR_VIOLATION'] if corridor else [])+(['MAP_COVERAGE_EXIT'] if coverage else [])+violations
        terminal=(events[0] if events else 'ROUTE_GOAL' if goal else
                  'RECORD_END' if e.frame>=e.last_frame else 'TIME_LIMIT' if e.tick>=200 else None)
        return dict(tick=int(e.tick),initial_task_sha256=identity(self.initial),
            route_unchanged=identity(asdict(e.route))==self.route_hash,
            supported_command=mode in ('KEEP','FOLLOW','STOP','EMERGENCY_STOP'),
            command=mode,station_m=float(station),goal=goal,events=events,
            terminal=terminal,collision_actor_ids=contacts,ego=plain(asdict(ego)),
            traffic=plain(getattr(e,'traffic_experiment',None)))
