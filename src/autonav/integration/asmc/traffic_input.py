"""Map accepted native lane intent into the unchanged shared rear selector."""
from dataclasses import dataclass,field
import numpy as np
from autonav.environment.five_behavior.geometry import LaneChangeCorridor

from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior.reactive_rear import maybe_attach
from autonav.environment.five_behavior.routes import mapped_route


@dataclass
class NativeTrafficContext:
    route: object
    lane_id: str = ''
    command_id: int = -1
    mode: Maneuver = Maneuver.KEEP
    merge_zones: list = field(default_factory=list)

    corridor: object = None

    def update(self, environment, command, feedback):
        if feedback.get('command_accepted') and command:
            ident=command['command_id']
            native_mode=command['maneuver']
            mode={0:Maneuver.KEEP,1:Maneuver.FOLLOW,2:Maneuver.MERGE,3:Maneuver.AVOID,
                  4:Maneuver.AVOID,5:Maneuver.STOP,6:Maneuver.STOP}[native_mode]
            lane=command.get('target_link')
            if native_mode==2:
                source=str(command.get('source_link'))
                matches=[zone for zone in self.merge_zones if zone['source_link']==source]
                if len(matches)!=1:raise ValueError('native merge target corridor is ambiguous or missing')
                # Native MERGE names the common successor as its target link;
                # rear selection needs the approached target lane before it.
                lane=matches[0]['target_lanes'][0].removeprefix('lane:')
            if lane is not None:lane=str(lane)
            # Advancing through links of the current route is not a lateral
            # route change. Rebuilding at every source_link loses its mapped
            # prefix and can reject an otherwise valid connected road.
            # Native command_accepted certifies input syntax, not execution.
            # PREPARING/WAITING/READY still follow the source maintenance path;
            # only COMMITTED/EXECUTING enter the lateral target corridor.
            # In particular, a waiting MERGE may name a future target whose
            # bounded mapped section cannot yet be constructed at the ego.
            lateral_active=feedback.get('execution_state') in (4,5)
            if native_mode in (2,3,4) and lateral_active and lane and lane!=self.lane_id:
                e=environment
                target=mapped_route(e._scenario,e.ego,e.frame,start_lane_id=int(lane),
                    goal_world=e.mission_goal,connected_endpoints=e.settings.get('mapped_boundary_projection')=='connected_endpoint_v2')
                shared_ids=set(self.route.boundary_ids)&set(target.boundary_ids)
                shared=[np.array([(p.x,p.y) for p in f.road_line.polyline])
                        for f in e._scenario.map_features
                        if int(f.id) in shared_ids and f.HasField('road_line') and len(f.road_line.polyline)>=2]
                self.corridor=LaneChangeCorridor(self.route,target,shared)
                self.route=target
                self.lane_id=lane
            self.mode=(Maneuver.KEEP if native_mode in (2,3,4) and not lateral_active
                       and self.corridor is None else mode)
            self.command_id=ident
        if self.corridor is not None and feedback.get('execution_state')==6:
            self.corridor=None
        environment.route=self.corridor if self.corridor is not None else self.route
        maybe_attach(environment,command_mode=self.mode,command_route=self.route)
