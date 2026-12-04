#!/usr/bin/env python3
"""Read-only composition of recorded collection, not policy evaluation.

Incrementally read complete JSONL prefixes. Retain compact facts, not paths or
replay tensors. No learner, simulator, NumPy, or accelerator imports.
"""
from autonav.paths import repository_root
import argparse
from collections import Counter, OrderedDict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

ROOT = repository_root()
MODES = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')
SCHEMA = 'five_behavior_collection_composition_v1'
STATIONARY_MPS = .1
_CACHE = OrderedDict()
_LOCK = threading.Lock()


def inside(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('composition input outside artifact directory')
    return path


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=bad_number)


def bad_number(value):
    raise ValueError('non-finite JSON number: '+value)


def compact(kind, row):
    if kind == 'decisions':
        sel = row['selection']
        return {k: row[k] for k in ('episode_uid', 'scene_id', 'start_frame', 'initial_mode', 'tick',
            'transition_inserted', 'delta_ticks')} | dict(xy=sel['anchor_world_xy'], yaw=sel['anchor_yaw'],
            selected=sel['selected_offset_m'], changed=sel['policy_action_changed'])
    if kind == 'ticks':
        return {k: row[k] for k in ('episode_uid', 'scene_id', 'start_frame', 'initial_mode', 'tick',
            'command', 'speed_mps', 'source', 'accepted', 'check_reason', 'stage', 'sample_valid',
            'flags', 'maneuver_completed', 'stop_resumed', 'terminal_reason')} | {
                k: row.get(k) for k in ('ego_after_world_xy_m', 'ego_after_yaw_rad', 'stop_goal_distance_m')}
    return row


class Journal:
    def __init__(self):
        self.offset = 0
        self.signature = None
        self.rows = {}
        self.sha = hashlib.sha256()

    def update(self, path, kind):
        if not path.exists():
            if self.signature is not None:
                self.__init__()
            return
        inside(path, path.parent)
        with path.open('rb') as stream:
            stat = path.stat()
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            old = self.signature
            if old and (signature[:2] != old[:2] or stat.st_size < old[2]
                        or (stat.st_size == old[2] and signature != old)):
                self.__init__()
            stream.seek(self.offset)
            limit = stat.st_size
            while stream.tell() < limit:
                start = stream.tell()
                line = stream.readline(limit-start)
                if not line or not line.endswith(b'\n'):
                    break  # don't consume an unfinished append
                row = compact(kind, json.loads(line, parse_constant=bad_number))
                key = row['episode_uid'] if kind == 'episodes' else (row['episode_uid'], row['tick'])
                if key in self.rows:
                    raise ValueError('duplicate '+kind+' record')
                self.rows[key] = row
                self.sha.update(line)
                self.offset = stream.tell()
            self.signature = signature

    def provenance(self):
        return dict(rows=len(self.rows), complete_prefix_bytes=self.offset,
                    complete_prefix_sha256=self.sha.hexdigest())


def compatibility(report, plan, repo):
    expected = report.get('versions', {}).get('source_sha256', {})
    changed, missing = [], []
    for name, sha in expected.items():
        path = inside(repo/name, repo)
        if not path.is_file():
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            changed.append(name)
    env_name = plan.get('configuration', {}).get('environment_configuration')
    tolerance = None
    config_changed = []
    for key, name in [('configuration_sha256', plan.get('configuration_path')),
                      ('environment_sha256', env_name),
                      ('selector_sha256', plan.get('configuration', {}).get('selector_configuration'))]:
        if name and report.get('versions', {}).get(key):
            path = inside(repo/name, repo)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != report['versions'][key]:
                config_changed.append(str(name))
            elif key == 'environment_sha256':
                tolerance = read(path).get('stop_position_tolerance_m')
    return dict(status='MISMATCH' if changed or missing or config_changed else 'MATCH' if expected else 'UNKNOWN',
                checked_source_files=len(expected), changed=changed, missing=missing,
                changed_configurations=config_changed, scope='SOURCE_AND_CONFIGURATION_ONLY'), tolerance


def post_position(tick, decisions):
    if tick.get('ego_after_world_xy_m') is not None:
        return tick['ego_after_world_xy_m'], tick.get('ego_after_yaw_rad'), 'logged_post_step'
    after = decisions.get((tick['episode_uid'], tick['tick']+1))
    if after:
        if (after['scene_id'],after['start_frame'],after['initial_mode']) != (tick['scene_id'],tick['start_frame'],tick['initial_mode']):
            raise ValueError('next anchor belongs to different scene')
        return after['xy'], after['yaw'], 'next_tick_pre_step_anchor'
    return None, None, 'unrecorded'


def classify_stop(t, decisions, tolerance):
    if t['source'] == 'HOLD' or t['stage'] == 'HOLD':
        return 'hold', 'hold_stage'
    target = t['command']['draft'].get('target_pose_world', {})
    if not target.get('valid') or tolerance is None:
        return 'unknown', 'unrecorded'
    xy, yaw, evidence = post_position(t, decisions)
    distance = t.get('stop_goal_distance_m')
    if distance is None and xy is not None:
        distance = math.dist(xy, target['value'][:2])
    if distance is None:
        return 'unknown', 'unrecorded'
    if distance <= tolerance:
        return 'at_goal_pending', evidence
    if xy is not None and yaw is not None:
        delta = [target['value'][i]-xy[i] for i in range(2)]
        if delta[0]*math.cos(yaw)+delta[1]*math.sin(yaw) > tolerance:
            return 'goal_ahead', evidence
    return 'outside_goal_other', evidence


def aggregate(root, report, plan, journals, repo):
    ticks, decisions, episodes = (journals[k].rows for k in ('ticks', 'decisions', 'episodes'))
    compat, tolerance = compatibility(report, plan, repo)
    by_mode, scenes, visits, starts, commands, completed = {}, {}, {}, {}, {}, {}
    for m in MODES:
        by_mode[m] = dict(ticks=0, valid_ticks=0, invalid_ticks=0, stationary_ticks=0, moving_ticks=0,
            unknown_speed_ticks=0, decisions=0, transitions=0, rejected_decisions=0,
            all_candidates_failed=0, adapter_changed=0, sources=Counter(), rejection_reasons=Counter(),
            terminal_at_command=Counter(), timeout_ticks=0)
        scenes[m], visits[m], starts[m], commands[m], completed[m] = {}, set(), set(), set(), set()
    identities, last = {}, {}
    switches = Counter()
    stop = Counter({k: 0 for k in ('hold','goal_ahead','at_goal_pending','outside_goal_other','unknown')})
    stop_evidence = Counter()
    released = set()
    pending_ticks = 0
    for key, t in ticks.items():
        uid, tick = key
        identity = (t['scene_id'], t['start_frame'], t['initial_mode'])
        if uid in identities and identities[uid] != identity:
            raise ValueError('cross-scene episode in tick log')
        identities[uid] = identity
        previous = last.get(uid)
        if tick != (previous['tick']+1 if previous else 0):
            raise ValueError('missing or reordered tick')
        m = t['command']['draft']['maneuver']
        s = by_mode[m]
        if previous and previous['command']['draft']['maneuver'] != m:
            switches[previous['command']['draft']['maneuver']+' → '+m] += 1
        last[uid] = t
        s['ticks'] += 1
        s['sources'][t['source']] += 1
        s['invalid_ticks'] += int(not t['sample_valid'])
        s['valid_ticks'] += int(t['sample_valid'])
        command = (uid, t['command']['command_id'])
        commands[m].add(command)
        if t['maneuver_completed']:
            completed[m].add(command)
        if t['stop_resumed']:
            released.add(command)
        if t['sample_valid']:
            speed = t['speed_mps']
            if speed is None or not math.isfinite(speed):
                s['unknown_speed_ticks'] += 1
            elif speed < STATIONARY_MPS:
                s['stationary_ticks'] += 1
                if m == 'STOP':
                    category, evidence = classify_stop(t, decisions, tolerance)
                    stop[category] += 1
                    stop_evidence[evidence] += 1
            else:
                s['moving_ticks'] += 1
        if t['terminal_reason']:
            s['terminal_at_command'][t['terminal_reason']] += 1
        s['timeout_ticks'] += int('MANEUVER_TIMEOUT' in t['flags'])
        d = decisions.get(key)
        if d is None:
            pending_ticks += int(t['source'] != 'HOLD')
            continue
        if (d['scene_id'],d['start_frame'],d['initial_mode']) != identity:
            raise ValueError('decision/tick identity mismatch')
        s['decisions'] += 1
        s['rejected_decisions'] += int(not t['accepted'])
        s['all_candidates_failed'] += int(d['selected'] is None)
        s['adapter_changed'] += int(d['changed'])
        if not t['accepted']:
            s['rejection_reasons'][t['check_reason']] += 1
        if d['transition_inserted']:
            s['transitions'] += 1
            visits[m].add(uid)
            starts[m].add((t['scene_id'], t['start_frame']))
            scene = scenes[m].setdefault(t['scene_id'], dict(transitions=0, episode_ids=set()))
            scene['transitions'] += 1
            scene['episode_ids'].add(uid)
    for uid, e in episodes.items():
        if uid not in identities or identities[uid] != (e['scene_id'],e['start_frame'],e['initial_mode']):
            raise ValueError('completed episode identity or tick log missing')
        if last[uid]['tick']+1 != e['physical_ticks']:
            raise ValueError('completed episode tick count mismatch')
    total_transitions = sum(s['transitions'] for s in by_mode.values())
    for m,s in by_mode.items():
        n = s['transitions']
        rows = sorted([dict(scene_id=name, transitions=x['transitions'], visits=len(x['episode_ids']),
            share=x['transitions']/n if n else None) for name,x in scenes[m].items()],
            key=lambda x: (-x['transitions'],x['scene_id']))
        s.update(unique_scenes=len(rows), unique_starts=len(starts[m]), episode_visits=len(visits[m]),
            repeated_visits=len(visits[m])-len(rows), top_scene_share=rows[0]['share'] if rows else None,
            share=n/total_transitions if total_transitions else None, scenes=rows,
            commands_observed=len(commands[m]), completed_commands=len(completed[m]),
            stationary_rate=s['stationary_ticks']/(s['moving_ticks']+s['stationary_ticks'])
                if s['moving_ticks']+s['stationary_ticks'] else None,
            rejection_rate=s['rejected_decisions']/s['decisions'] if s['decisions'] else None,
            reset_eligible_train_scenes=report.get('coverage',{}).get('train',{}).get(m,{}).get('unique_scenes'))
    outcomes = {}
    for m in MODES:
        rows = [e for e in episodes.values() if e['initial_mode']==m]
        outcomes[m] = dict(episodes=len(rows), unique_scenes=len({e['scene_id'] for e in rows}),
            terminal_reasons=dict(Counter(e['terminal_reason'] for e in rows)),
            invalid_data_episodes=sum(bool(e.get('invalid_ticks')) for e in rows))
    report_counts = report.get('collected_by_mode',{})
    return dict(schema=SCHEMA, run=root.name, scope='COLLECTION_COMPOSITION_NOT_PERFORMANCE',
        generated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
        mode=report['mode'], status='READY', resumed_from=report.get('resumed_from'),
        local_transitions=total_transitions, ticks=len(ticks), completed_episodes=len(episodes),
        active_episodes=len(set(identities)-set(episodes)), by_mode=by_mode, stop=dict(stop),
        stop_position_evidence=dict(stop_evidence), stop_goal_tolerance_m=tolerance,
        stationary_threshold_mps=STATIONARY_MPS, actual_mode_switches=dict(switches),
        stop_released_commands=len(released),
        stop_restarted_commands=sum(e.get('stop_restarted_commands',0) for e in episodes.values()),
        stop_waiting_at_end_episodes=sum(bool(e.get('stop_waiting_at_end')) for e in episodes.values()),
        outcomes_by_initial_mode=outcomes, compatibility=compat,
        alignment=dict(ticks_awaiting_decision=pending_ticks,
            decisions_awaiting_tick=sum(k not in ticks for k in decisions),
            collected_report=report_counts,
            local_minus_report={m:by_mode[m]['transitions']-report_counts.get(m,0) for m in MODES}),
        provenance={k:j.provenance() for k,j in journals.items()},
        notes=['이 output의 실제 명령별 수집 기록입니다. 재개 전 경험/replay 배치/정책 성능 평가와 구분합니다.',
               '장면 비중은 저장된 유효 전이 수 기준입니다. 명령 전환으로 시작 가능 장면 목록 밖에서도 경험할 수 있습니다.',
               '정지/이동은 유효 물리 tick의 실행 후 속도 기준입니다. HOLD는 새 SAC 경험을 추가하지 않습니다.',
               '목표 앞 정지는 원인/실패 확정이 아닙니다. 신호·앞차 조건과 함께 해석해야 합니다.',
               'STOP 해제와 실제 이동 재개는 구분합니다. 이동 재개 수는 완료 episode 기록만 포함합니다.',
               '명령 전환 횟수는 전환 성공률이 아닙니다. 종료 사유는 시작 행동별 별도 표입니다.'])


def snapshot(root, repo=ROOT):
    root, repo = Path(root).resolve(), Path(repo).resolve()
    with _LOCK:
        report = read(inside(root/'report.json',root))
        if (report.get('versions',{}).get('runner') != 'five_behavior_joint_v1'
                or report.get('mode') not in ('JOINT_TRAINING','INTEGRATION_SMOKE_ONLY')):
            raise ValueError('not a five-behavior collection run')
        plan = read(inside(root/'plan.json',root))
        journals = _CACHE.setdefault(root, {k:Journal() for k in ('ticks','decisions','episodes')})
        _CACHE.move_to_end(root)
        while len(_CACHE)>4:
            _CACHE.popitem(last=False)
        try:
            # Episode summaries are written after their ticks/decisions. Snapshot
            # them first so a newly completed episode can't outrun the tick prefix.
            for kind in ('episodes','ticks','decisions'):
                journals[kind].update(root/(kind+'.jsonl'),kind)
            return aggregate(root,report,plan,journals,repo)
        except Exception:
            _CACHE.pop(root,None)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=snapshot(args.run)
    output=args.output or args.run/'visualization/five-behavior/composition.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(output)
    print(f'수집 구성 저장: {output}\n전이 {result["local_transitions"]} · 실제 tick {result["ticks"]} · 완료 episode {result["completed_episodes"]}\n새 학습/정책 실행 없음 · 주행 성능 평가 아님')


if __name__=='__main__':
    main()
