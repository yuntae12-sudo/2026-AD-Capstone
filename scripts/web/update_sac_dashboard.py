#!/usr/bin/env python3
"""Publish a dated workspace snapshot for the existing read-only dashboard."""
from autonav.paths import repository_root, entrypoint_paths
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zoneinfo import ZoneInfo

from scripts.project_catalog import summary as catalog_summary

ROOT = repository_root()
SCOPE = 'SAC_PROJECT_STATUS'
FIVE_FILES = (
    'configs/experiments/sac_five_behavior_v1.json',
    'scripts/training/train_sac_five_behavior.py',
    'src/autonav/environment/five_behavior/environment.py',
    'src/autonav/environment/five_behavior/observation.py',
    'src/autonav/training/sac/five_behavior.py',
)
JOINT_FILES = ('scripts/training/train_sac_five_behavior.py',
    'src/autonav/scenarios/five_behavior_manifest.py', 'src/autonav/training/sac/provenance.py',
    'src/autonav/planning/sac/inference.py', 'src/autonav/evaluation/sac/five_behavior.py',
    'src/autonav/control/pd.py', 'src/autonav/safety/trajectory.py',
    'src/autonav/training/sac/five_behavior_collection.py',
    'src/autonav/training/sac/five_behavior_runner.py', 'configs/experiments/sac_five_behavior_joint_v1.json')


def read(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def processes(repo):
    """Match actual scripts in this checkout; monitors do not count as training."""
    found = []
    names = {'train_sac_hybrid_pilot.py': {'run': 'training', 'evaluate': 'evaluation', 'render-gifs': 'render'},
             'train_sac_five_behavior.py': {'smoke': 'integration', 'train': 'training',
                                           'resume': 'training', 'evaluate': 'evaluation'},
             'sac_five_behavior.py': {'verify': 'verification', 'inventory': 'inventory'},
             'sac_experiment.py': {'run': 'training'},
             'run_sac_online.py': 'training', 'run_pure_sac_experiment.py': 'training',
             'evaluate_sac_models.py': 'evaluation', 'evaluate_sac_fan_recovery.py': 'evaluation',
             'evaluate_ppo_sac.py': {'run': 'evaluation'},
             'render_sac_evaluation.py': 'render'}
    for directory in Path('/proc').glob('[0-9]*'):
        try:
            cwd = (directory / 'cwd').resolve(strict=True)
            args = (directory / 'cmdline').read_bytes().decode().strip('\0').split('\0')
            for index, argument in enumerate(args):
                modes = names.get(Path(argument).name)
                if modes and (cwd / argument).resolve() in entrypoint_paths(repo, Path(argument).name):
                    role = modes if isinstance(modes,str) else modes.get(args[index + 1] if index + 1 < len(args) else '')
                    if role:
                        found.append(dict(pid=int(directory.name), role=role, script=Path(argument).name))
                    break
        except (OSError, UnicodeError):
            continue
    return found


def source_matches(repo, report):
    source = report.get('source_sha256', report.get('versions', {}).get('source_sha256'))
    if not isinstance(source, dict) or not source:
        return False
    for name, expected in source.items():
        path = (repo / name).resolve()
        if not path.is_relative_to(repo) or not path.is_file() or digest(path) != expected:
            return False
    return True


def ppo_sac_runs(repo):
    """Discover frozen-model evaluations without importing numerical code."""
    from collections import Counter
    from scripts.web.sac_five_behavior_dashboard import process_info
    found = []
    for directory in (repo / 'outputs').iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        path = directory / 'report.json'
        report = read(path)
        if report.get('scope') != 'FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION':
            continue
        alive = False
        info = process_info(report.get('pid'))
        if info and info['state'] != 'Z' and str(report.get('process_start_ticks')) == info['start']:
            args = info['argv']
            try:
                index = next(i for i, a in enumerate(args) if Path(a).name == 'evaluate_ppo_sac.py')
                target = next((a.split('=', 1)[1] for a in args[index:] if a.startswith('--output=')), None)
                if target is None:
                    target = args[args.index('--output', index) + 1]
                alive = (args[index + 1] == 'run' and
                         (info['cwd'] / args[index]).resolve() == (repo / 'scripts/evaluation/evaluate_ppo_sac.py').resolve() and
                         (info['cwd'] / target).resolve() == directory.resolve())
            except (StopIteration, ValueError, IndexError):
                pass
        state = report.get('status', 'UNKNOWN')
        if state == 'RUNNING' and not alive:
            state = 'INTERRUPTED_NO_PROCESS'
        episodes = report.get('episodes', [])
        actions = sum((Counter(r.get('ppo_decisions', {})) for r in episodes), Counter())
        actions.update((report.get('current_episode') or {}).get('ppo_decisions', {}))
        current = report.get('current_episode') or {}
        executed = sum((Counter(r.get('executed_decisions', {})) for r in episodes), Counter())
        shadow = sum((Counter(r.get('shadow_ppo_predictions', {})) for r in episodes), Counter())
        executed.update(current.get('executed_decisions', {}))
        shadow.update(current.get('shadow_ppo_predictions', {}))
        found.append(dict(name=directory.name, status=state, process_alive=alive,
            denominator=report.get('denominator', {}), completed_episodes=len(report.get('episodes', [])),
            finished_episodes=sum(bool(r.get('episode_finished')) for r in episodes),
            physical_ticks=report.get('physical_ticks', 0), current_episode=report.get('current_episode'),
            ppo_decisions=dict(actions), outcomes=dict(Counter(r['outcome'] for r in episodes)),
            max_ticks_per_episode=report.get('max_ticks_per_episode', 0),
            performance_qualified=False, training_updates=0, forced_actions=bool(report.get('forced_actions', False)),
            diagnostic=bool(report.get('diagnostic_plan')),
            executed_decisions=dict(executed), shadow_ppo_predictions=dict(shadow),
            report_path=str(path.relative_to(repo / 'outputs')), modified=path.stat().st_mtime))
    return sorted(found, key=lambda r: r['modified'], reverse=True)


def build_status(repo, active=None):
    repo = Path(repo).resolve()
    files = {name: digest(repo / name) for name in FIVE_FILES if (repo / name).is_file()}
    config = read(repo / FIVE_FILES[0])
    reports = []
    joint_inputs = []
    joint_runs = []
    for directory in (repo / 'outputs').iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        path = directory / 'report.json'
        value = read(path)
        if value.get('versions', {}).get('runner') == 'five_behavior_joint_v1':
            if value.get('status') == 'INPUTS_CHECKED_NOT_EXECUTED':
                joint_inputs.append(dict(status=value['status'], source_matches=source_matches(repo, value),
                    path=str(path.relative_to(repo/'outputs')), modified=path.stat().st_mtime))
            elif value.get('mode') in ('JOINT_TRAINING', 'INTEGRATION_SMOKE_ONLY'):
                joint_runs.append(dict(name=directory.name, mode=value['mode'], status=value.get('status'),
                    updates=value.get('updates', 0), checkpoint_roundtrip_verified=value.get('checkpoint_roundtrip_verified', False),
                    modified=path.stat().st_mtime))
        if value.get('scope') not in ('FIVE_BEHAVIOR_SYNTHETIC_INTEGRATION', 'FIVE_BEHAVIOR_RESET_INVENTORY'):
            continue
        reports.append(dict(scope=value['scope'], status=value.get('status', 'UNKNOWN'),
            source_matches=source_matches(repo, value), performance_evaluation=False,
            path=str(path.relative_to(repo / 'outputs')), modified=path.stat().st_mtime))
    reports.sort(key=lambda value: value['modified'], reverse=True)
    verification = next((r for r in reports if r['scope'] == 'FIVE_BEHAVIOR_SYNTHETIC_INTEGRATION'), None)
    inventory = next((r for r in reports if r['scope'] == 'FIVE_BEHAVIOR_RESET_INVENTORY'), None)
    def git(*args):
        result = subprocess.run(['git', *args], cwd=repo, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    return dict(scope=SCOPE, checked_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
        branch=git('branch', '--show-current'), head=git('rev-parse', 'HEAD'),
        experiment_catalog=catalog_summary(repo),
        ppo_sac_runs=ppo_sac_runs(repo),
        uncommitted=bool(git('status', '--porcelain')), processes=processes(repo) if active is None else active,
        five_behavior=dict(code_present=len(files) == len(FIVE_FILES), source_sha256=files,
            declared_status=config.get('status'), verification=verification, inventory=inventory,
            joint_code_present=all((repo/p).is_file() for p in JOINT_FILES),
            joint_input=max(joint_inputs, key=lambda x:x['modified'], default=None),
            joint_runs=sorted(joint_runs, key=lambda x:x['modified'], reverse=True),
            learned_policy_verified=False),
        note='개발 기록은 최대15초, 선택한 실행의 보고서·tick·학습 수치는 5초마다 다시 읽습니다. 자동으로 학습을 시작하지 않습니다.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    value = build_status(ROOT)
    destination = ROOT / 'outputs/sac_dashboard_project/current.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=destination.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        temporary = Path(handle.name)
    temporary.replace(destination)
    print('웹 개발 기록 갱신:', destination.relative_to(ROOT))
    print('확인 시각:', value['checked_at'], '· 확인된 작업:', len(value['processes']))
    print('학습·평가·웹 서버를 시작하지 않았습니다.')


if __name__ == '__main__':
    main()
