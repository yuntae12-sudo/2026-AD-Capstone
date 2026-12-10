"""Read recorded decisions, never rerun a policy or simulator.

Ego poses are PRE-step anchors. Result speeds/stages are POST-step facts.
Missing anchors (including an unlogged terminal pose) are never interpolated.
Background agents/signals are the original log replay at start_frame + tick.
"""
from autonav.paths import repository_root
from collections import Counter, OrderedDict
from datetime import datetime
import hashlib
import json
import math
import re
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import numpy as np

SCHEMA = 'five_behavior_recorded_trace_v1'
MODES = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')
_CACHE = OrderedDict()
_LOCK = threading.Lock()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def contained(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('trace input outside its artifact directory')
    return path


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def rows(path, uid=None):
    """Read a fixed append prefix, ignoring ONLY an unfinished final line."""
    path = Path(path)
    contained(path, path.parent)
    selected, sha = [], hashlib.sha256()
    with path.open('rb') as stream:
        remaining = path.stat().st_size
        while remaining:
            line = stream.readline(remaining)
            remaining -= len(line)
            if not line.endswith(b'\n'):
                break
            if uid is not None and uid.encode() not in line:
                continue
            item = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if uid is None or item.get('episode_uid') == uid:
                sha.update(line)
                selected.append(item)
    return selected, sha.hexdigest()


def trace_context(root, source='collection'):
    """Keep collection and fixed-checkpoint evaluation evidence disjoint."""
    root = Path(root).resolve()
    parent = read_json(contained(root/'report.json', root))
    if parent.get('versions', {}).get('runner') != 'five_behavior_joint_v1':
        raise ValueError('not a five-behavior runner')
    if source == 'collection':
        episodes, _ = rows(root/'episodes.jsonl') if (root/'episodes.jsonl').exists() else ([], '')
        scope=('RECORDED_POLICY_COMPARISON' if parent.get('scope')=='FIVE_BEHAVIOR_POLICY_COMPARISON' else
               'RECORDED_SHORT_DRIVE_DIAGNOSTIC' if parent.get('scope')=='SHORT_DRIVE_DIAGNOSTIC'
               else 'RECORDED_COLLECTION_NOT_VALIDATION')
        return root, parent, episodes, scope
    if not re.fullmatch(r'validation-update-\d{7}', source):
        raise ValueError('unknown trace source')
    log_root = contained(root/source, root)
    report = read_json(contained(log_root/'report.json', root))
    if (report.get('scope') != 'DEVELOPMENT_VALIDATION' or report.get('status') != 'COMPLETE'
            or report.get('deterministic') is not True or report.get('versions') != parent['versions']):
        raise ValueError('evaluation is incomplete or belongs to different runtime versions')
    if int(source.rsplit('-', 1)[1]) != report.get('updates'):
        raise ValueError('evaluation update does not match source directory')
    if not report.get('checkpoint'):
        raise ValueError('evaluation checkpoint identity missing')
    contained(report['checkpoint'], root/'checkpoints')
    return log_root, report, report['episodes'], 'RECORDED_DEVELOPMENT_VALIDATION'


def sources(root):
    root = Path(root).resolve()
    result = []
    for folder in sorted(root.glob('validation-update-*'), reverse=True):
        if folder.is_symlink():
            continue
        try:
            _, report, episodes, _ = trace_context(root, folder.name)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        result.append(dict(id=folder.name, label=f"고정 모델 평가 · update {report['updates']:,}",
                           updates=report['updates'], checkpoint=report['checkpoint'], episodes=len(episodes)))
    return result + [dict(id='collection', label='학습 중 수집 · 모델이 갱신되는 기록')]


def index(root, source='collection'):
    root = Path(root).resolve()
    _, report, episodes, scope = trace_context(root, source)
    ids = [e['episode_uid'] for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate episode UID')
    return dict(schema=SCHEMA, run=root.name, scope=scope, source=source, sources=sources(root),
        checkpoint=report.get('checkpoint'), updates=report.get('updates'),
        mode=report.get('mode'), generated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
        manifest_sha256=report['versions']['manifest_sha256'], completed_episodes=len(episodes),
        episodes=[dict(uid=e['episode_uid'], scene_id=e['scene_id'], start_frame=e['start_frame'],
            initial_mode=e['initial_mode'], modes=list(e['ticks_by_mode']),
            ticks=e['physical_ticks'], terminal=e['terminal_reason'],
            rejected=e['rejected_proposals'], decisions=e['policy_decisions'],
            ordinal=i+1) for i, e in enumerate(episodes)][-100:])


def optional(value):
    return value.get('value') if isinstance(value, dict) and value.get('valid') else None


def nearest(polyline, point):
    xy = np.asarray(polyline, float)
    if len(xy) < 2:
        return None
    d = np.diff(xy, axis=0)
    norm = np.sum(d*d, axis=1)
    f = np.clip(np.sum((point-xy[:-1])*d, axis=1)/np.maximum(norm, 1e-12), 0, 1)
    return float(np.linalg.norm(point-(xy[:-1]+f[:, None]*d), axis=1).min())


def scene_for(root, episode, report):
    from autonav.scenarios.womd20 import parse_scenario
    plan = read_json(contained(root/'plan.json', root))
    container=root.parent
    outputs=(repository_root()/'outputs').resolve()
    # Short comparisons group before/after in one folder below outputs. Still
    # restrict both the run and its manifest to the repository's artifact root.
    if report.get('scope') in ('SHORT_DRIVE_DIAGNOSTIC', 'FIVE_BEHAVIOR_POLICY_COMPARISON') and root.is_relative_to(outputs):
        container=outputs
    manifest_path = contained(plan['manifest'], container)
    raw = manifest_path.read_bytes()
    if digest(raw) != report['versions']['manifest_sha256']:
        raise ValueError('manifest SHA changed since run')
    manifest = json.loads(raw)
    row = next((r for r in manifest['rows'] if (r['scene_id'], r['start_frame'], r['mode']) ==
                (episode['scene_id'], episode['start_frame'], episode['initial_mode'])), None)
    if not row or row['split'] == 'test' or row['raw_sha256'] != episode['raw_sha256']:
        raise ValueError('episode/manifest identity mismatch or unopened test')
    raw = contained(manifest_path.parent/row['cached_proto'], manifest_path.parent).read_bytes()
    if digest(raw) != row['raw_sha256']:
        raise ValueError('raw scenario SHA mismatch')
    proto = parse_scenario(raw)
    if proto.scenario_id != episode['scene_id']:
        raise ValueError('raw scenario ID mismatch')
    return proto, row


def context(proto, positions):
    low, high = np.min(positions, axis=0)-45, np.max(positions, axis=0)+45
    features, lanes = [], {}
    for f in proto.map_features:
        kind = f.WhichOneof('feature_data')
        if kind in ('lane', 'road_line', 'road_edge'):
            pts = [[p.x, p.y] for p in getattr(f, kind).polyline]
        elif kind in ('crosswalk', 'speed_bump', 'driveway'):
            pts = [[p.x, p.y] for p in getattr(f, kind).polygon]
            if pts: pts.append(pts[0])
        elif kind == 'stop_sign':
            pts = [[f.stop_sign.position.x, f.stop_sign.position.y]]
        else:
            continue
        if kind == 'lane': lanes[f.id] = pts
        if pts and np.all(np.max(pts, axis=0)>=low) and np.all(np.min(pts, axis=0)<=high):
            features.append(dict(id=f.id, kind=kind, xy=pts))
    return features, lanes


def summarize(episode, frames):
    decisions = [f for f in frames if f['decision'] is not None]
    anchors = [f for f in frames if f['ego'] is not None]
    distances = [math.dist(a['ego']['xy'], b['ego']['xy']) for a, b in zip(anchors, anchors[1:])
                 if b['tick'] == a['tick']+1]
    by_mode = {}
    for mode in MODES:
        selected = [f for f in frames if f['mode'] == mode]
        ds = [f for f in selected if f['decision'] is not None]
        checks = [c for f in ds for c in f['decision']['checks']]
        by_mode[mode] = dict(ticks=len(selected), decisions=len(ds),
            rejected=sum(not f['result']['accepted'] for f in ds),
            all_candidates_failed=sum(f['decision']['selected_offset_m'] is None for f in ds),
            reasons=dict(Counter(f['result']['check_reason'] for f in ds if not f['result']['accepted'])),
            candidate_checks=len(checks), candidate_reasons=dict(Counter(c['reason'] for c in checks)),
            violation_checks=dict(Counter(v for c in checks for v in c.get('violations', []))),
            stationary_ticks=sum(f['result']['speed_mps']<.1 for f in selected),
            stationary_accepted=sum(f['result']['speed_mps']<.1 and f['result']['accepted'] for f in ds),
            stages=dict(Counter(f['result']['stage'] for f in selected)))
    last = anchors[-1] if anchors else None
    notes = []
    stop = [f for f in anchors if f['mode']=='STOP']
    if stop and stop[-1]['target_distance_m'] is not None and not episode['completed_commands'].get('STOP'):
        notes.append(f"STOP 완료 기록 없음. 마지막 기록 위치와 정지 목표 간 거리 {stop[-1]['target_distance_m']:.2f}m. HOLD/해제 문제와 목표 도달 실패를 구분합니다.")
    for mode in ('MERGE', 'AVOID'):
        s = by_mode[mode]
        if s['ticks']:
            notes.append(f"{mode}: 경로 선택 실패 {s['all_candidates_failed']}/{s['decisions']}회, 정지 속도에서 검사 통과 {s['stationary_accepted']}회. 경로 검사 통과는 행동 완료가 아닙니다.")
    if episode['terminal_reason'] == 'COLLISION':
        contacts = [c for f in frames for c in f['result'].get('collision_contacts', [])]
        if contacts:
            notes.append('충돌 상대 ID와 자차 기준 상대 위치·속도는 실제 충돌 검사 시점의 기록입니다. 중심 위치의 앞/뒤 표시는 접촉 면 자체를 뜻하지 않습니다.')
        else:
            notes.append('이 실행 기록에는 충돌 상대 ID/접촉 방향이 없어 최종 접촉 상대를 판정할 수 없습니다.')
    if any(c['reason']=='UNRESOLVED_SWEEP' for f in decisions for c in f['decision']['checks']):
        notes.append('UNRESOLVED_SWEEP는 실제 충돌 판정이 아닙니다. checker가 요구한 adaptive 시간 간격이2ms 하한보다 작아 안전 판정을 거절한 결과입니다.')
    return dict(by_mode=by_mode, recorded_anchor_count=len(anchors), physical_ticks=len(frames),
        contiguous_recorded_distance_m=sum(distances), final_recorded_tick=last['tick'] if last else None,
        final_target_distance_m=last['target_distance_m'] if last else None,
        final_target_lane_distance_m=last['target_lane_distance_m'] if last else None,
        terminal=episode['terminal_reason'], completed_commands=episode['completed_commands'],
        stop_restarted_commands=episode['stop_restarted_commands'], notes=notes)


def smoke_update_boundary(root, report):
    """Explicit inference, only for a completed one-update smoke and same runner.

    A version hash match is required because decisions do not save model hashes.
    State and random-sample changes still confound causal before/after claims.
    """
    runner=repository_root()/'src/autonav/training/sac/five_behavior_runner.py'
    expected=report['versions'].get('source_sha256',{}).get('src/autonav/training/sac/five_behavior_runner.py')
    if (report.get('mode')!='INTEGRATION_SMOKE_ONLY' or report.get('status')!='COMPLETE'
            or report.get('updates')!=1 or not expected or digest(runner.read_bytes())!=expected):
        return None
    ticks,_=rows(root/'ticks.jsonl');decisions,_=rows(root/'decisions.jsonl')
    mode={(t['episode_uid'],t['tick']):t['command']['draft']['maneuver'] for t in ticks}
    counts=Counter()
    for d in decisions:
        if d['transition_inserted']:
            counts[mode[d['episode_uid'],d['tick']]]+=1
        if sum(counts.values())>=5 and all(counts[m]>=1 for m in MODES):
            return dict(episode_uid=d['episode_uid'],after_tick=d['tick']+d['delta_ticks']-1,
                transition_ordinal=sum(counts.values()),counts=dict(counts),
                evidence='inferred_from_hash_verified_runner_and_recorded_transition_order')
    return None


def reactive_actor_overlay(actors, traffic, recorded, tick):
    """Never display a reactive actor at its original logged position."""
    if not traffic or traffic.get('selected_actor_id') is None or tick<=traffic['activation_tick']:
        return actors
    oid=traffic['selected_actor_id']
    snapshot=recorded.get(tick)
    if not snapshot or snapshot.get('selected_actor_id')!=oid or 'valid' not in snapshot:
        raise ValueError('missing actual reactive actor snapshot')
    actors=[a for a in actors if a['id']!=oid]
    if snapshot['valid']:
        if any(k not in snapshot for k in ('position','yaw','length','width','speed_mps')):
            raise ValueError('reactive pose was not recorded; cannot fabricate GIF geometry')
        actors.append(dict(id=oid,xy=snapshot['position'],yaw=snapshot['yaw'],length=snapshot['length'],
            width=snapshot['width'],speed=snapshot['speed_mps'],kind=1,source='RECORDED_REACTIVE_STATE'))
    return actors


def build(root, uid, source='collection'):
    root = Path(root).resolve()
    log_root, report, episodes, scope = trace_context(root, source)
    episode = next((e for e in episodes if e['episode_uid']==uid), None)
    if episode is None:
        raise ValueError('only a completed episode can be viewed')
    proto, row = scene_for(root, episode, report)
    if source != 'collection' and row['split'] != 'validation':
        raise ValueError('evaluation trace must use validation scenes')
    ticks, tick_hash = rows(log_root/'ticks.jsonl', uid)
    decisions, decision_hash = rows(log_root/'decisions.jsonl', uid)
    if ([t['tick'] for t in ticks] != list(range(episode['physical_ticks']))
            or len(decisions) != episode['policy_decisions']):
        raise ValueError('incomplete or duplicated episode logs')
    by_tick = {d['tick']: d for d in decisions}
    if len(by_tick) != len(decisions) or not set(by_tick).issubset(t['tick'] for t in ticks):
        raise ValueError('duplicate or out-of-range decision tick')
    for r in ticks+decisions:
        if (r['scene_id'], r['start_frame'], r['initial_mode']) != (episode['scene_id'], episode['start_frame'], episode['initial_mode']):
            raise ValueError('cross-scene episode record')
    poses = [d['selection']['anchor_world_xy'] for d in decisions]
    features, lanes = context(proto, poses)
    ego_track = proto.tracks[proto.sdc_track_index]
    observed_poses={}
    context_hash=None
    context_path=log_root/'context.jsonl'
    if report.get('context_trace') and context_path.is_file():
        raw=context_path.read_bytes();context_hash=digest(raw)
        for line in raw.splitlines():
            record=json.loads(line)
            # Only explicit episode identity can supply otherwise absent HOLD
            # poses. Legacy files without IDs retain their existing semantics.
            if record.get('episode_uid')!=uid:continue
            if (record['scene_id'],record['start_frame'],record['initial_mode'])!=(episode['scene_id'],episode['start_frame'],episode['initial_mode']):
                raise ValueError('cross-scene current-state context')
            if record['tick'] in observed_poses:raise ValueError('duplicate current-state context')
            observed_poses[record['tick']]=record
    traffic=episode.get('traffic_experiment')
    recorded_traffic={r['tick']:r for r in episode.get('traffic_trace',[])}
    if report.get('traffic_semantics',{}).get('model','log_replay')!='log_replay' and not traffic:
        raise ValueError('reactive report requires episode traffic evidence')
    frames = []
    for t in ticks:
        tick = t['tick']; frame = episode['start_frame']+tick
        if not 0 <= frame < len(proto.timestamps_seconds):
            raise ValueError('tick outside raw timeline')
        d = by_tick.get(tick); draft = t['command']['draft']
        anchor = d['selection'] if d else None
        xy = anchor['anchor_world_xy'] if anchor else None
        ego_state = ego_track.states[frame]
        ego = dict(xy=xy, yaw=anchor['anchor_yaw'], length=ego_state.length, width=ego_state.width,
                   speed=math.hypot(*anchor['anchor_velocity_world']), source='LOGGED_PRE_STEP_ANCHOR') if xy is not None else None
        if ego is None and tick in observed_poses:
            record=observed_poses[tick]
            if record['frame']!=frame or record['command']['command_id']!=t['command']['command_id']:
                raise ValueError('current-state context time/command mismatch')
            observed=record['ego'];xy=observed['position']
            ego=dict(xy=xy,yaw=observed['yaw'],length=observed['length'],width=observed['width'],
                     speed=math.hypot(*observed['velocity']),source='LOGGED_PRE_STEP_CONTEXT')
        target = optional(draft.get('target_pose_world'))
        lane = optional(draft.get('target_lane_id'))
        ego_after_xy = t.get('ego_after_world_xy_m')
        ego_after = (dict(xy=ego_after_xy, yaw=t.get('ego_after_yaw_rad'),
                          length=t.get('ego_after_length_m', ego_track.states[frame].length),
                          width=t.get('ego_after_width_m', ego_track.states[frame].width),
                          source='LOGGED_POST_STEP_STATE') if ego_after_xy is not None else None)
        actors = []
        for track in proto.tracks:
            if track.id == ego_track.id or frame >= len(track.states): continue
            s = track.states[frame]
            if s.valid and (xy is None or math.dist(xy, [s.center_x, s.center_y]) <= 65):
                actors.append(dict(id=track.id, xy=[s.center_x, s.center_y], yaw=s.heading,
                    length=s.length, width=s.width, speed=math.hypot(s.velocity_x,s.velocity_y),
                    kind=track.object_type))
        actors=reactive_actor_overlay(actors,traffic,recorded_traffic,tick)
        signals = [dict(lane=s.lane, state=s.state, xy=[s.stop_point.x,s.stop_point.y])
                   for s in proto.dynamic_map_states[frame].lane_states] if frame<len(proto.dynamic_map_states) else []
        decision = None
        if d:
            sel=d['selection']; checks={c['offset_m']:c for c in sel['checks']}
            decision=dict(selected_offset_m=sel['selected_offset_m'], checks=sel['checks'],
                reference=sel['center_reference'], original_xy=sel['original_sac_xy'], submitted_xy=d['submitted_xy'],
                candidates=[dict(c, check=checks.get(c['offset_m'])) for c in sel['proposal_candidates']],
                transition_inserted=d['transition_inserted'], delta_ticks=d['delta_ticks'])
        frames.append(dict(tick=tick, raw_frame=frame, time_s=tick*.1, mode=draft['maneuver'],
            command_id=t['command']['command_id'], ego=ego, ego_after=ego_after,
            actors=actors, signals=signals,traffic=recorded_traffic.get(tick),
            target_pose=target, target_lane=lane, source_lane=draft['source_lane_id'],
            target_agent=optional(draft.get('target_agent_id')), direction=draft['direction'],
            target_distance_m=math.dist(xy,target[:2]) if xy is not None and target else None,
            target_lane_distance_m=nearest(lanes[lane],np.asarray(xy)) if xy is not None and lane in lanes else None,
            result={k:t[k] for k in ('source','accepted','check_reason','speed_mps','stage','reward_training',
                'maneuver_completed','stop_resumed','terminal_reason','flags')} | {
                    'check_diagnostics': t.get('check_diagnostics'),
                    'collision_contacts': t.get('collision_contacts', []),
                    'stop_goal_distance_m': t.get('stop_goal_distance_m'),
                }, decision=decision))
    update_boundary=smoke_update_boundary(root,report) if source == 'collection' else None
    payload=dict(schema=SCHEMA, run=root.name, scope=scope, source=source,
        checkpoint=report.get('checkpoint'), updates=report.get('updates'),
        inference_checkpoint=report.get('inference_checkpoint'),model_updates=report.get('model_updates'),
        policy_kind=report.get('policy_kind','sac'),task_semantics=report.get('task_semantics'),
        traffic_semantics=report.get('traffic_semantics',{'model':'log_replay'}),
        mode=report.get('mode', 'FIXED_POLICY_EVALUATION'), episode=episode, split=row['split'], frames=frames, map=features,
        smoke_update_boundary=update_boundary,
        provenance=dict(manifest_sha256=report['versions']['manifest_sha256'], raw_sha256=row['raw_sha256'],
            ticks_selected_sha256=tick_hash, decisions_selected_sha256=decision_hash,
            context_sha256=context_hash,
            episode_sha256=digest(json.dumps(episode,sort_keys=True).encode()),
            source='saved_log_only_no_policy_or_simulation_rerun', ego='pre-step policy anchors or explicitly episode-bound saved context',
            actors=('selected rear: recorded simulated state; other actors: original non-SDC log' if traffic
                    else 'original non-SDC log at start_frame + tick'),
            missing='terminal post-step ego pose, fallback trajectory and forced-HOLD poses are not fabricated'),
        summary=summarize(episode, frames))
    if update_boundary and update_boundary['episode_uid']==uid:
        payload['summary']['notes'].insert(0,
            f"smoke 모델 전환: tick {update_boundary['after_tick']} 실행 뒤 SAC 1회 업데이트. "
            "그다음 결정부터 갱신 모델입니다(동일 runner SHA와 경험 순서로 추론). 상태·표본도 바뀌므로 업데이트만의 인과 효과로 확정하지 않습니다.")
    json.dumps(payload, allow_nan=False)
    return payload


def cached_build(root, uid, source='collection'):
    """Cache only closed episodes, bounded to 8; serialize concurrent requests."""
    root=Path(root).resolve()
    log_root, _, _, _ = trace_context(root, source)
    paths=[root/'plan.json', root/'report.json', log_root/'report.json', log_root/'ticks.jsonl', log_root/'decisions.jsonl']
    if source == 'collection': paths.append(root/'episodes.jsonl')
    if (log_root/'context.jsonl').is_file():paths.append(log_root/'context.jsonl')
    signature=tuple((p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    key=(str(root),source,uid,signature)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key]=build(root,uid,source)
            while len(_CACHE)>8: _CACHE.popitem(last=False)
        _CACHE.move_to_end(key)
        return _CACHE[key]
