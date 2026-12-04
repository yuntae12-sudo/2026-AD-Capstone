"""Read-only five-behavior dashboard adapter. No learner/Waymax imports."""
from autonav.paths import repository_root, entrypoint_paths
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

ROOT = repository_root()
MODES = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')
RUN_MODES = ('JOINT_TRAINING', 'INTEGRATION_SMOKE_ONLY')


def read(path):
    try:
        if Path(path).is_symlink():
            return {}
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def report_for(root):
    value = read(Path(root)/'report.json')
    return value if (value.get('versions', {}).get('runner') == 'five_behavior_joint_v1'
                     and value.get('mode') in RUN_MODES) else {}


def process_info(pid):
    try:
        directory = Path('/proc')/str(int(pid))
        stat = (directory/'stat').read_text().rsplit(') ', 1)[1].split()
        return dict(state=stat[0], start=stat[19], cwd=(directory/'cwd').resolve(strict=True),
                    argv=(directory/'cmdline').read_bytes().decode().strip('\0').split('\0'))
    except (OSError, ValueError, TypeError, IndexError, UnicodeError):
        return None


def process_matches(report, output, allowed=('smoke', 'train', 'resume', 'evaluate')):
    """Old runners lack start_ticks: require actual script, command and output.

    A PID existing by itself never proves this run is alive. Also works with
    resumed runs whose output name differs from the original checkpoint.
    """
    if not report.get('pid'):
        return any(process_matches(dict(pid=int(p.name)), output, allowed)
                   for p in Path('/proc').glob('[0-9]*'))
    info = process_info(report.get('pid'))
    if not info or info['state'] == 'Z':
        return False
    if report.get('process_start_ticks') is not None and str(report['process_start_ticks']) != info['start']:
        return False
    args = info['argv']
    try:
        index = next(i for i, a in enumerate(args) if Path(a).name == 'train_sac_five_behavior.py')
        script = (info['cwd']/args[index]).resolve()
        out = next((a.split('=', 1)[1] for a in args[index:] if a.startswith('--output=')), None)
        if out is None:
            out = args[args.index('--output', index)+1]
        return (script in entrypoint_paths(ROOT, 'train_sac_five_behavior.py') and args[index+1] in allowed
                and (info['cwd']/out).resolve() == Path(output).resolve())
    except (StopIteration, IndexError, ValueError):
        return False


def last_line(path, budget=65536):
    """Bounded read; ignore an incomplete append or a first partial line."""
    try:
        if Path(path).is_symlink():
            return {}
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            offset = max(0, stream.tell()-budget)
            stream.seek(offset)
            lines = stream.read().split(b'\n')[:-1]
            if offset:
                lines = lines[1:]
        for line in reversed(lines):
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    return value
            except (ValueError, UnicodeError):
                continue
    except OSError:
        pass
    return {}


def safe_path(path, root):
    value = Path(path).resolve()
    if not value.is_relative_to(Path(root).resolve()):
        raise ValueError('artifact outside run')
    return value


def stamp(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.


def modes_summary(episodes, coverage):
    result = {}
    for mode in MODES:
        rows = [r for r in episodes if r.get('initial_mode') == mode]
        valid = [r for r in rows if r.get('invalid_ticks', 0) == 0]
        n = len(valid)
        available = coverage.get('validation', {}).get(mode, {}).get('unique_scenes', 0)
        result[mode] = dict(episodes=len(rows), scorable_episodes=n,
            unique_scenes=len({r['scene_id'] for r in rows}), available_unique_scenes=available,
            status='DATA_ERRORS' if len(rows) != n else 'EVALUATED' if n else 'NOT_EVALUATED',
            route_goal_rate=sum(r.get('terminal_reason') == 'ROUTE_GOAL' for r in valid)/n if n else None,
            collision_rate=sum(r.get('terminal_reason') == 'COLLISION' for r in valid)/n if n else None,
            task_completion_rate=(sum(r.get('completed_commands', {}).get(mode, 0)>0 for r in valid)/n
                                  if n and mode in ('MERGE', 'AVOID', 'STOP') else None),
            stop_restart_episodes=sum(r.get('stop_restarted_commands', 0)>0 for r in valid) if mode == 'STOP' else None,
            stop_waiting_episodes=sum(bool(r.get('stop_waiting_at_end')) for r in valid) if mode == 'STOP' else None,
            invalid_data_episodes=len(rows)-n,
            rejected_proposals=sum(r.get('rejected_proposals', 0) for r in rows),
            policy_decisions=sum(r.get('policy_decisions', 0) for r in rows),
            physical_ticks=sum(r.get('physical_ticks', 0) for r in rows))
    return result


def evaluations(root, outputs, report):
    """Only validation bound to this run's checkpoint, never episodes.jsonl."""
    candidates = list(root.glob('validation-update-*/report.json'))
    candidates.extend(Path(outputs).glob('*/report.json'))
    found = []
    for path in candidates:
        try:
            safe_path(path, outputs)
            item = read(path)
            if (item.get('scope') != 'DEVELOPMENT_VALIDATION'
                    or item.get('versions') != report.get('versions')):
                continue
            checkpoint = safe_path(item.get('checkpoint', ''), root/'checkpoints')
            metadata = read(checkpoint/'manifest.json')
            if (not metadata.get('episode_boundary') or metadata.get('versions') != report['versions']
                    or metadata.get('run_state', {}).get('progress', {}).get('updates') != item.get('updates')):
                continue
            episodes = item.get('episodes', [])
            progress = min(1., len(episodes)/item['expected_episodes']) if item.get('expected_episodes', 0)>0 else None
            # Newer producer reports may identify the process; otherwise a nested
            # evaluation shares the training process. No idle stale RUNNING badge.
            status = item.get('status', 'UNKNOWN')
            alive = status == 'RUNNING' and (
                process_matches(item, path.parent, ('evaluate',)) or
                (path.parent.parent == root and process_matches(report, root)))
            display = 'PROCESS_NOT_RUNNING' if status == 'RUNNING' and not alive else status
            found.append(dict(id=str(path.relative_to(outputs)), path=str(path.relative_to(outputs)),
                updates=item.get('updates', 0), status=display, saved_status=status,
                process_alive=alive, completed_episodes=len(episodes), expected_episodes=item.get('expected_episodes', 0),
                progress=progress, current_model=item.get('updates') == report.get('updates'),
                by_mode=modes_summary(episodes, report.get('coverage', {})),
                episodes=episodes, error=item.get('error'), modified=stamp(path)))
        except (ValueError, TypeError, OSError):
            continue
    return sorted(found, key=lambda r: (r['updates'], r['modified']), reverse=True)


def snapshot(root, outputs, report):
    from autonav.evaluation.sac.report_metrics import curve

    root, outputs = Path(root).resolve(), Path(outputs).resolve()
    plan = read(root/'plan.json')
    smoke = report['mode'] == 'INTEGRATION_SMOKE_ONLY'
    alive = process_matches(report, root)
    saved = report.get('status', 'UNKNOWN')
    state = 'PROCESS_NOT_RUNNING' if saved == 'RUNNING' and not alive else saved
    counts = {m: report.get('collected_by_mode', {}).get(m, 0) for m in MODES}
    replay = {m: report.get('replay_by_mode', {}).get(m, 0) for m in MODES}
    minimum = plan.get('minimum_replay_per_mode', 1 if smoke else 64)
    warmup = report.get('warmup_target', plan.get('warmup_target', 5 if smoke else 5000))
    updates = report.get('updates', 0)
    target = report.get('update_target', plan.get('update_target', 1 if smoke else 1000))
    missing = [m for m in MODES if replay[m] < minimum]
    history = evaluations(root, outputs, report)
    active_evaluation = next((r for r in history if r['status'] == 'RUNNING'), None)
    latest_tick = last_line(root/'ticks.jsonl')
    latest_update = last_line(root/'updates.jsonl')
    # A complete update line can lead the less-frequent aggregate report.
    updates = max(updates, latest_update.get('update', 0))
    for evaluation in history:
        evaluation['current_model'] = evaluation['updates'] == updates
    stored = report.get('replay_size', 0)
    if state != 'RUNNING':
        phase = 'COMPLETE' if state == 'COMPLETE' else 'STOPPED'
    elif active_evaluation:
        phase = 'EVALUATION'
    elif updates >= target:
        phase = 'FINISHING_EPISODE'
    elif stored < warmup:
        phase = 'SELF_WARMUP'
    elif missing:
        phase = 'MODE_COVERAGE'
    else:
        phase = 'SAC_UPDATES'
    last_activity = max(stamp(root/f) for f in ('report.json', 'ticks.jsonl', 'updates.jsonl', 'latest-checkpoint.json'))
    latest_checkpoint = read(root/'latest-checkpoint.json')
    checkpoint = None
    try:
        path = safe_path(latest_checkpoint.get('path', ''), root/'checkpoints')
        if (path/'manifest.json').is_file():
            checkpoint = dict(path=str(path.relative_to(outputs)), updates=latest_checkpoint.get('updates'),
                              episodes=latest_checkpoint.get('episodes'))
    except ValueError:
        pass
    links = [dict(label=f, path=str((root/f).relative_to(outputs))) for f in
             ('report.json', 'plan.json', 'preflight.json', 'latest-checkpoint.json') if (root/f).is_file()]
    links += [dict(label=f"개발 평가 · update {r['updates']}", path=r['path']) for r in history]
    config = plan.get('configuration', {})
    def relative_input(value):
        try:
            return str(Path(value).resolve().relative_to(ROOT))
        except (ValueError, TypeError):
            return str(value or '')
    live_tick = {k: latest_tick.get(k) for k in ('scene_id', 'initial_mode', 'tick', 'stage', 'source',
                                              'speed_mps', 'terminal_reason')}
    live_tick['mode'] = latest_tick.get('command', {}).get('draft', {}).get('maneuver')
    return dict(name=root.name, kind='five_behavior_joint', trace_api=True, collection_api=True, mode=report['mode'], smoke=smoke,
        state=state, saved_state=saved, process_alive=alive, pid=report.get('pid'), phase=phase,
        updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
        report_updated_at=datetime.fromtimestamp(stamp(root/'report.json'), ZoneInfo('Asia/Seoul')).isoformat(),
        activity_age_seconds=max(0., time.time()-last_activity),
        elapsed_seconds=report.get('elapsed_seconds', 0), device=plan.get('device'), seed=config.get('seed'),
        warmup=dict(collected=stored, target=warmup), updates=updates, update_target=target,
        minimum_replay_per_mode=minimum, collected_by_mode=counts, replay_by_mode=replay,
        actual_ticks_by_mode=report.get('actual_ticks_by_mode', {}), missing_collection_modes=missing,
        ready_for_update=stored>=warmup and not missing,
        valid_transitions=report.get('valid_transitions', 0), physical_ticks=report.get('physical_ticks', 0),
        episodes=report.get('episodes', 0), current_tick=live_tick, checkpoint=checkpoint,
        checkpoint_roundtrip_verified=report.get('checkpoint_roundtrip_verified', False),
        coverage=report.get('coverage', {}), evaluations=history, active_evaluation=active_evaluation,
        missing_validation_modes=report.get('missing_validation_modes', []),
        error=report.get('error'), resumed_from=report.get('resumed_from'),
        initialization=report.get('initialization', report.get('versions', {}).get('initialization')),
        traffic_semantics=report.get('traffic_semantics', report.get('versions', {}).get('traffic_semantics', {'model':'log_replay'})),
        manifest=relative_input(plan.get('manifest')), configuration=relative_input(plan.get('configuration_path')),
        arms=[dict(arm='joint', updates=updates, total=target, curve=curve(root/'updates.jsonl'))],
        links=links, media=[], workers=[], logs=[dict(name=f, tail=json.dumps(last_line(root/f), ensure_ascii=False, indent=2))
            for f in ('updates.jsonl', 'episodes.jsonl') if (root/f).is_file()])
