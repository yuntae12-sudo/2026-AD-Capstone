"""Synthetic Scenario protobuf fixtures run through real Waymax (not WOMD evidence)."""
import numpy as np
from autonav.contracts.planning import Maneuver, DT, ContractError
from autonav.scenarios.road_geometry import project, sample
from autonav.scenarios.vendor.waymo_open_dataset.protos import scenario_pb2


def scene(stopped=False, signal=False, merge=True):
    p=scenario_pb2.Scenario(scenario_id='five-mode-synthetic',sdc_track_index=0,current_time_index=0)
    p.timestamps_seconds.extend(np.arange(200)*.1)
    speed=0. if stopped else 4.
    for oid,y,x,v in [(11,0,0,speed),(22,0,45,2.),(33,4,110,4.),(44,-4,110,4.)]:
        track=p.tracks.add(id=oid,object_type=1)
        for tick in range(200):
            track.states.add(center_x=x+v*tick*.1,center_y=y,center_z=0,velocity_x=v,velocity_y=0,
                heading=0,length=4,width=2,height=1.5,valid=True)
    xs=np.arange(-20,251,5)
    def target_y(x):
        return 4.*np.clip((70.-x)/40.,0.,1.) if merge else 4.
    for fid,y,kind in [(10,-6,'road_edge'),(20,-2,'road_line'),(30,2,'road_line'),(40,6,'road_edge')]:
        feature=getattr(p.map_features.add(id=fid),kind);feature.type=1
        for x in xs[::-1] if y==6 else xs:
            feature.polyline.add(x=float(x),y=target_y(x)+2. if fid==40 else y,z=0)
    if merge:
        line=p.map_features.add(id=31).road_line;line.type=1
        for x in xs[xs<=70]:line.polyline.add(x=float(x),y=target_y(x)-2.,z=0)
    for lid,y,left,right in [(1,0,30,20),(2,4,40,30),(3,-4,20,10)]:
        lane=p.map_features.add(id=lid).lane;lane.type=1;lane.speed_limit_mph=30
        lane_x=xs[xs<=70] if merge and lid in (1,2) else xs
        if merge and lid==2:right=31
        for x in lane_x: lane.polyline.add(x=float(x),y=target_y(x) if lid==2 else y,z=0)
        for side,fid in [('left',left),('right',right)]:
            getattr(lane,side+'_boundaries').add(lane_start_index=0,lane_end_index=len(lane_x)-1,
                boundary_feature_id=fid,boundary_type=1)
        if lid==1:
            lane.left_neighbors.add(feature_id=2,self_start_index=0,self_end_index=len(lane_x)-1,
                neighbor_start_index=0,neighbor_end_index=len(lane_x)-1)
            lane.right_neighbors.add(feature_id=3,self_start_index=0,self_end_index=len(lane_x)-1,
                neighbor_start_index=0,neighbor_end_index=len(lane_x)-1)
        if merge and lid in (1,2):lane.exit_lanes.append(9)
    if merge:
        # Connected synthetic convergence, never independent WOMD evidence.
        joint=p.map_features.add(id=9).lane
        joint.type=1;joint.speed_limit_mph=30;joint.entry_lanes.extend([1,2])
        for x in xs[xs>=70]:joint.polyline.add(x=float(x),y=0,z=0)
        for side,fid in [('left',30),('right',20)]:
            getattr(joint,side+'_boundaries').add(lane_start_index=0,lane_end_index=len(joint.polyline)-1,
                boundary_feature_id=fid,boundary_type=1)
    if signal:
        for tick in range(200):
            light=p.dynamic_map_states.add().lane_states.add(lane=1,state=1 if tick<35 else 3)
            light.stop_point.x=25;light.stop_point.y=0
    return p


def _motion_reference(e, token):
    """A gradual development input, still emitted as exactly 30 points over 3s.

    The shared interpolator reconstructs derivatives from sampled positions. Its
    piecewise jerk can exceed that of the source quintic. Speed/lateral transitions
    therefore use an 8s polynomial instead of forcing the target within 3s/5s.
    This is not a learned planner or a guarantee of acceptance in arbitrary scenes;
    the unchanged common checker and PD must accept the resulting proposal.
    """
    ego = e.planning_anchor(token)
    start = project(e.route.center, ego.position)[0]
    desired = min(e.command.draft.desired_speed_mps, e.route.speed_limit(ego.position), 15.)
    draft = e.command.draft
    if draft.maneuver == Maneuver.FOLLOW and e.target_cache is not None:
        target = e.target_cache
        position = target.position + target.velocity * (e.tick-e.target_last_tick) * DT
        gap = project(e.route.center, position)[0]-start-(ego.length+target.length)/2
        desired = max(0., min(desired, target.speed + .5 * (
            gap-draft.minimum_gap_m-draft.time_gap_s*ego.speed)))
    duration = 8.
    end = start + .5*(ego.speed+desired)*duration
    if end > e.route.length:
        raise ContractError('development reference exceeds route coverage')
    position = sample(e.route.center, end)
    tangent = project(e.route.center, position)[2]
    coefficients = np.zeros((2, 6))
    coefficients[:, 1] = ego.velocity*duration
    coefficients[:, 2] = ego.acceleration*duration**2/2
    rhs = np.stack([
        position-ego.position-coefficients[:, 1]-coefficients[:, 2],
        desired*tangent*duration-coefficients[:, 1]-2*coefficients[:, 2],
        -2*coefficients[:, 2],
    ], axis=-1)
    matrix = np.array([[1., 1., 1.], [3., 4., 5.], [6., 12., 20.]])
    coefficients[:, 3:] = np.linalg.solve(matrix, rhs.T).T
    z = np.arange(1, 31)*DT/duration
    points = ego.position + np.sum(
        coefficients[None, :, :]*z[:, None, None]**np.arange(6), axis=-1)
    return e.proposal_from_world(points, token, model_version='five-mode-motion-development-v2')


def reference_proposal(e,token):
    if e.command.draft.maneuver != Maneuver.STOP:
        return _motion_reference(e,token)
    ego=e.planning_anchor(token)
    start=project(e.route.center,ego.position)[0]
    goal=project(e.route.center,e.command.draft.target_pose_world[:2])[0]
    speed=ego.speed
    a=float(np.dot(ego.acceleration,project(e.route.center,ego.position)[2]))
    s=start;positions=[]
    for _ in range(30):
        distance=max(goal-s,0.)
        desired=-min(e.settings['stop_comfort_decel_mps2'],speed**2/max(2*distance,0.01))
        # Match original generator's interpolation headroom, not a new checker limit.
        a=float(np.clip(desired,a-.15,a+.15))
        a=max(a,-speed/DT)
        s+=max(0.,speed*DT+.5*a*DT**2)
        speed=max(0.,speed+a*DT)
        positions.append(sample(e.route.center,s))
    return e.proposal_from_world(np.array(positions),token,model_version='five-mode-integration-reference')
