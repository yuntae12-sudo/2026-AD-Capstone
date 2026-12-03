"""Versioned schema3 extension: current signals and lifecycle memory only."""
import numpy as np
from autonav.contracts.observation import CoreObservation, PPOObservation
from autonav.contracts.planning import Maneuver, Direction, rotation
from autonav.environment.womd_control.geometry import project


def extend_observation(e, core):
    f={k:v.copy() for k,v in core.features.items()}
    m={k:v.copy() for k,v in core.field_masks.items()}
    items={k:v.copy() for k,v in core.item_masks.items()}
    r=rotation(e.ego.yaw)
    signals=e._signals()
    ids=sorted(e.known_signals,key=lambda i: np.linalg.norm(e.known_signals[i]-e.ego.position))
    if len(ids)>8:
        raise ValueError('required signal slots overflow')
    for i,lane in enumerate(ids):
        point=e.known_signals[lane]
        f['signals'][i,:2]=np.clip((point-e.ego.position)@r/100.,-5,5)
        state=int(signals[lane].state) if lane in signals else 0
        f['signals'][i,2+min(max(state,0),8)]=1.
        f['signals'][i,11]=float(lane in signals)
        m['signals'][i]=True
        items['signals'][i]=True
    # Previous fixed-provider code reserves these fields. Versions MUST differ.
    f['execution'][22:25]=[min(e.dwell*0.1/20.,5.),
        np.clip((project(e.route.center,e.ego.position)[0]-e.command_start_s)/100.,-5,5),
        float(bool(e.stop_reasons))]
    m['execution'][22:25]=True
    return CoreObservation(f,m,items)


def ppo_observation(e, core):
    choices=e.candidates()
    values=np.zeros((5,19),np.float32)
    fields=np.zeros((5,19),bool)
    mask=np.zeros(5,bool)
    agents=np.full((5,3),-1,np.int32)
    lanes=np.full(5,-1,np.int32)
    tokens=['']*5
    # IDs are bindings in the command cache; never fabricate array slot indices.
    # Resolve by the same deterministic lane ordering used in build_observation.
    features={int(f.id):f for f in e._scenario.map_features}
    lane_order=[]
    for lane_id,feature in features.items():
        if feature.HasField('lane') and len(feature.lane.polyline)>=2:
            xy=np.array([(p.x,p.y) for p in feature.lane.polyline])
            if np.any(np.linalg.norm(np.diff(xy,axis=0),axis=1)<1e-6):
                continue
            distance=np.linalg.norm(project(xy,e.ego.position)[1]-e.ego.position)
            lane_order.append((0 if lane_id in e.route.lane_ids else 1,distance,lane_id))
    lane_slots={row[2]:i for i,row in enumerate(sorted(lane_order)[:16])}
    r=rotation(e.ego.yaw)
    for i,mode in enumerate(Maneuver):
        if mode not in choices:
            continue
        draft=choices[mode][0]
        values[i,i]=1
        values[i,5+list(Direction).index(draft.direction)]=1
        values[i,8]=draft.desired_speed_mps/30
        fields[i,:9]=True
        for j,v,scale in [(9,draft.time_gap_s,20),(10,draft.minimum_gap_m,100)]:
            if v is not None:
                values[i,j]=v/scale;fields[i,j]=True
        if draft.target_pose_world is not None:
            pose=draft.target_pose_world
            values[i,11:15]=[*(np.clip((pose[:2]-e.ego.position)@r/100,-5,5)),
                             np.sin(pose[2]-e.ego.yaw),np.cos(pose[2]-e.ego.yaw)]
            fields[i,11:15]=True
        values[i,15:]=[draft.target_pose_world is not None,draft.target_agent_id is not None,
                       draft.target_lane_id is not None,0.05]
        fields[i,15:]=True
        mask[i]=True
        target_slot=lane_slots.get(draft.target_lane_id,-1)
        lanes[i]=target_slot
        if draft.target_lane_id is not None and target_slot<0:
            mask[i]=False
        # Current object slots can be resolved from actual XY, unique within tolerance.
        for j,oid in enumerate((draft.target_agent_id,draft.preferred_front_id,draft.preferred_rear_id)):
            if oid is None:
                continue
            other=e._objects().get(oid)
            if other is None:
                mask[i]=False;continue
            xy=np.clip((other.position-e.ego.position)@r/100,-5,5)
            possible=np.flatnonzero(core.item_masks['agents'][2] &
                (np.max(np.abs(core.features['agents'][2,:,:2]-xy),axis=1)<1e-6))
            if len(possible)!=1:
                mask[i]=False
            else:
                agents[i,j]=possible[0]
        tokens[i]=e._candidate_token(mode) if mask[i] else ''
    return PPOObservation(e.token,core,values,fields,agents,lanes,mask,tuple(tokens))
