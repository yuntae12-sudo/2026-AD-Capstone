"""Synthetic Scenario protobuf fixtures run through real Waymax (not WOMD evidence)."""
import numpy as np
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
