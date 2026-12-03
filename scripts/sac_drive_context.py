"""Current-state diagnostics for bounded drives, never policy inputs."""
from dataclasses import asdict
import numpy as np
from autonav.contracts.planning import to_wire
from autonav.environment.womd_control.geometry import project
from autonav.environment.womd_control.control import SceneObjects


def plain(value):
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    if isinstance(value, dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):return [plain(v) for v in value]
    return value


def checker_prediction_snapshot(e, objects):
    """Record the checker forecast separately from raw observed actor fields.

    IDs are attached only when current pose/size uniquely matches an observed
    actor. Cached/disappeared targets or ambiguous matches remain explicit.
    These are model forecasts, never the later recorded WOMD positions.
    """
    actors=e._check_objects();scene=SceneObjects(actors)
    times=(1.,2.,3.);points=[scene.positions_at(t) for t in times]
    result=[]
    for i,o in enumerate(actors):
        ids=[oid for oid,raw in objects.items()
             if np.array_equal(raw.position,o.position) and raw.yaw==o.yaw
             and raw.length==o.length and raw.width==o.width]
        result.append(dict(observed_id=ids[0] if len(ids)==1 else None,
            observed_id_candidates=ids,position=o.position,velocity=o.velocity,
            prediction_deceleration_mps2=o.prediction_deceleration_mps2,
            prediction_acceleration_mps2=o.prediction_acceleration_mps2,
            predicted_xy=[p[i] for p in points]))
    return dict(model=e.settings.get('experimental_prediction',{}).get('model','constant_velocity'),
        velocity_model=e.settings.get('experimental_prediction_velocity'),
        times_s=times,semantics='CHECKER_FORECAST_NOT_FUTURE_GROUND_TRUTH',actors=result)


def drive_context(e, row):
    ego=e.ego
    s,_,forward=project(e.route.center,ego.position)
    normal=np.array([-forward[1],forward[0]])
    objects=e._objects()
    lead=e._lead();obstruction=e._avoid_target()
    selected={oid:o for oid,o in objects.items()
              if np.linalg.norm(o.position-ego.position)<50. or oid in (lead,obstruction)}
    return plain(dict(episode_uid=e.episode_uid,scene_id=row['scene_id'],start_frame=row['start_frame'],
        initial_mode=row['mode'],tick=e.tick,frame=e.frame,ego=asdict(ego),
        memory=asdict(e.memory),command=to_wire(e.command),stage=e.feedback.stage.value,
        stop_reasons=sorted(e.stop_reasons),served_signs=sorted(e.stop_sign_served),
        lead=lead,obstruction=obstruction,route_s=s,route_length=e.route.length,
        route_goal_s=e.route.goal_s,objects_semantics='RAW_CURRENT_OBSERVATIONS_NOT_CHECKER_FORECASTS',
        checker_predictions=checker_prediction_snapshot(e,objects),objects={oid:dict(asdict(o),
            route_ahead_m=project(e.route.center,o.position)[0]-s,
            lateral_m=(o.position-ego.position)@normal,
            fully_in_route=e.route.contains(o.position,o.yaw,o.length,o.width))
            for oid,o in selected.items()}))
