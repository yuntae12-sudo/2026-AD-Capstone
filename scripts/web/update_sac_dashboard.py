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

from autonav.catalog import summary as catalog_summary

ROOT = repository_root()
SCOPE = 'SAC_PROJECT_STATUS'
FIVE_FILES = (
    'configs/environment/five_behavior_base.json',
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
    'src/autonav/training/sac/five_behavior_runner.py', 'configs/training/sac.json')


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
             'evaluate_asmc_pd.py': 'evaluation',
             'replay_ppo_failure.py': 'diagnostic',
             'train_ppo_sac.py': {'collect': 'collection', 'train': 'training'},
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
            current_lane_bounds_trial=bool(report.get('current_lane_bounds_trial', False)),
            minimum_sweep_interval_s=report.get('minimum_sweep_interval_s',.002),
            footprint_refinement_trial=report.get('footprint_refinement_trial',False),
            partitioned_evaluation=bool(report.get('partition_execution')),
            executed_decisions=dict(executed), shadow_ppo_predictions=dict(shadow),
            report_path=str(path.relative_to(repo / 'outputs')), modified=path.stat().st_mtime))
    return sorted(found, key=lambda r: r['modified'], reverse=True)


def ppo_comparisons(repo):
    """Saved paired analyses are not simulator runs or performance approvals."""
    found = []
    for directory in (repo / 'outputs').iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        path = directory / 'report.json'
        report = read(path)
        if report.get('scope') != 'PPO_SAC_PAIRED_REPORT_COMPARISON':
            continue
        found.append(dict(name=directory.name, status=report.get('status'), axis=report.get('axis'),
            comparable=report.get('comparable', False), changed_axis=report.get('changed_axis', False),
            paired_conditions=report.get('paired_conditions', 0), unique_scenes=report.get('unique_scenes', 0),
            reasons=report.get('reasons', []), by_supplier=report.get('by_supplier', {}),
            independent_test=False, performance_qualified=False,
            report_path=str(path.relative_to(repo / 'outputs')), modified=path.stat().st_mtime))
    return sorted(found, key=lambda r: r['modified'], reverse=True)


def ppo_failure_replays(repo):
    from scripts.web.sac_five_behavior_dashboard import process_info
    found=[]
    for path in (repo/'outputs').glob('*/report.json'):
        if not path.resolve().is_relative_to((repo/'outputs').resolve()):continue
        r=read(path)
        if r.get('scope')!='RECORDED_TRAINING_FAILURE_DIAGNOSTIC' or 'episode_index' not in r:continue
        info=process_info(r.get('pid'));alive=False
        if info and info['state']!='Z' and info['start']==str(r.get('process_start_ticks')):
            try:
                argv=info['argv'];i=next(i for i,a in enumerate(argv) if Path(a).name=='replay_ppo_failure.py')
                target=next((a.split('=',1)[1] for a in argv[i:] if a.startswith('--output=')),None)
                if target is None:target=argv[argv.index('--output',i)+1]
                alive=((info['cwd']/argv[i]).resolve()==(repo/'scripts/evaluation/replay_ppo_failure.py').resolve()
                       and (info['cwd']/target).resolve()==path.parent.resolve())
            except (StopIteration,ValueError,IndexError):pass
        state=r.get('status','UNKNOWN')
        if state=='RUNNING' and not alive:state='INTERRUPTED_NO_PROCESS'
        found.append(dict(name=path.parent.name,status=state,process_alive=alive,
            episode_index=r['episode_index'],physical_ticks=r.get('physical_ticks',0),
            minimum_sweep_interval_s=r.get('minimum_sweep_interval_s',.002),
            footprint_refinement_trial=r.get('footprint_refinement_trial',False),
            refinement_enabled=bool(r.get('refinement_module') or r.get('footprint_refinement_trial')),refinement_attempts=r.get('refinement_attempts',0),
            outcome=r.get('outcome'),inputs_unchanged=r.get('inputs_unchanged'),
            policy_after_recorded_prefix=r.get('policy_after_recorded_prefix'),
            experimental_traffic=r.get('experimental_traffic'),traffic_actor_ids=r.get('traffic_actor_ids',[]),
            capture_ticks=r.get('capture_ticks',[]),captured_ticks=r.get('captured_ticks',[]),
            generation_conflicts=r.get('generation_conflicts',0),first_generation_conflict=r.get('first_generation_conflict'),
            independent_test=False,performance_qualified=False,candidate_adopted=False,
            report_path=str(path.relative_to(repo/'outputs')),modified=path.stat().st_mtime))
    return sorted(found,key=lambda row:row['modified'],reverse=True)


def ppo_saved_diagnostics(repo):
    """Completed nested audits only; never infer a live run from these files."""
    outputs = repo / 'outputs'
    paths = set(outputs.glob('*/*audit.json')) | set(outputs.glob('*/*/audit.json')) | set(outputs.glob('*/regression-comparison.json'))
    scopes = {'RECORDED_TRAINING_FAILURE_DIAGNOSTIC',
              'ISOLATED_GENERATOR_NINE_CASE_REGRESSION_AUDIT',
              'PAIRED_TRAFFIC_SCOPE_DEVELOPMENT_COMPARISON',
              'AVOID_SELECTION_EXECUTION_STUDY'}
    found = []
    for path in sorted(paths):
        if not path.resolve().is_relative_to(outputs.resolve()):
            continue
        report = read(path)
        if report.get('scope') not in scopes or report.get('status') != 'COMPLETE':
            continue
        found.append(dict(name=str(path.parent.relative_to(outputs)), scope=report['scope'],
            status='COMPLETE', runs=report.get('completed_runs', report.get('runs', report.get('conditions', 0))),
            unique_scenes=report.get('unique_training_scenes', report.get('unique_scenes', 0)),
            rows=report.get('rows', []), outcomes=report.get('outcomes', {}),
            pairs=report.get('pairs'),aggregate=report.get('aggregate'),summary=report.get('summary'),
            identical_cases=sum(bool(r.get('equal_ego_execution'))
                                for r in (report.get('rows') or report.get('case_details', []))),
            refinement_attempts=report.get('refinement_attempts'),
            comparison_status=report.get('comparison_status'),
            candidate_adopted=False, independent_test=False, performance_qualified=False,
            report_path=str(path.relative_to(outputs)), modified=path.stat().st_mtime))
    return sorted(found, key=lambda row: row['modified'], reverse=True)


def asmc_comparisons(repo):
    found=[]
    for path in (repo/'outputs').glob('*/report.json'):
        if not path.resolve().is_relative_to((repo/'outputs').resolve()):continue
        report=read(path)
        if report.get('scope')!='ASMC_PPO_DIAGNOSTIC_COMPARISON':continue
        found.append(dict(name=path.parent.name,status=report.get('status'),
            paired_conditions=report.get('paired_conditions',0),unique_scenes=report.get('unique_scenes',0),
            summary=report.get('summary',{}),reasons=report.get('reasons',[]),
            shared_world_matched=bool(report.get('shared_world',{}).get('matched')),
            native_execution_coverage=report.get('native_execution_coverage',{}),
            comparable=False,performance_qualified=False,independent_test=False,
            report_path=str(path.relative_to(repo/'outputs')),modified=path.stat().st_mtime))
    return sorted(found,key=lambda row:row['modified'],reverse=True)


def asmc_pd_runs(repo):
    """Native adapter diagnostics remain distinct from a qualified baseline."""
    from scripts.web.sac_five_behavior_dashboard import process_info
    found=[]
    for path in (repo/'outputs').glob('*/report.json'):
        if not path.resolve().is_relative_to((repo/'outputs').resolve()):continue
        report=read(path)
        if report.get('scope')!='NATIVE_ASMC_PD_DEVELOPMENT_DIAGNOSTIC':continue
        info=process_info(report.get('pid'));alive=False
        if info and info['state']!='Z' and str(report.get('process_start_ticks'))==info['start']:
            try:
                args=info['argv'];i=next(i for i,a in enumerate(args) if Path(a).name=='evaluate_asmc_pd.py')
                target=next((a.split('=',1)[1] for a in args[i:] if a.startswith('--output=')),None)
                if target is None:target=args[args.index('--output',i)+1]
                alive=((info['cwd']/args[i]).resolve()==(repo/'scripts/evaluation/evaluate_asmc_pd.py').resolve()
                       and (info['cwd']/target).resolve()==path.parent.resolve())
            except (StopIteration,IndexError,ValueError):pass
        state=report.get('status','UNKNOWN')
        if state=='RUNNING' and not alive:state='INTERRUPTED_NO_PROCESS'
        episodes=report.get('episodes',[])
        found.append(dict(name=path.parent.name,status=state,process_alive=alive,
            denominator=report.get('denominator',{}),completed_conditions=len(episodes),
            finished_episodes=sum(bool(e.get('episode_finished')) for e in episodes),
            physical_ticks=report.get('physical_ticks',0),current_episode=report.get('current_episode'),
            outcomes=report.get('outcomes',{}),elapsed_s=report.get('elapsed_s'),
            terminal_protocol=report.get('terminal_protocol'),
            invalid_control_references=sum(e.get('plan_failures',{}).get('INVALID_CONTROL_REFERENCE',0) for e in episodes),
            womd_extensions=sorted({name for e in episodes+([report['current_episode']] if report.get('current_episode') else [])
                                    for name in e.get('adaptation',{}).get('womd_extensions',[])}),
            baseline_qualified=False,performance_qualified=False,independent_test=False,
            report_path=str(path.relative_to(repo/'outputs')),modified=path.stat().st_mtime))
    return sorted(found,key=lambda row:row['modified'],reverse=True)


def ppo_training_runs(repo):
    """PPO updates and collection probes are distinct from evaluated performance."""
    from scripts.web.sac_five_behavior_dashboard import process_info
    found=[]
    for directory in (repo/'outputs').iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        path=directory/'report.json';report=read(path)
        if report.get('scope')!='PPO_TRAINING_FROZEN_SAC':
            continue
        info=process_info(report.get('pid'));alive=False
        if info and info['state']!='Z' and str(report.get('process_start_ticks'))==info['start']:
            args=info['argv']
            try:
                i=next(i for i,a in enumerate(args) if Path(a).name=='train_ppo_sac.py')
                target=next((a.split('=',1)[1] for a in args[i:] if a.startswith('--output=')),None)
                if target is None:target=args[args.index('--output',i)+1]
                alive=(args[i+1] in ('train','collect') and
                    (info['cwd']/args[i]).resolve()==(repo/'scripts/training/train_ppo_sac.py').resolve() and
                    (info['cwd']/target).resolve()==directory.resolve())
            except (StopIteration,ValueError,IndexError):
                pass
        status=report.get('status','UNKNOWN')
        if status=='RUNNING' and not alive:status='INTERRUPTED_NO_PROCESS'
        found.append(dict(name=directory.name,status=status,process_alive=alive,
            denominator=report.get('denominator',{}),physical_ticks=report.get('physical_ticks',0),
            decisions=report.get('decisions',0),training_updates=report.get('training_updates',0),
            action_coverage=report.get('action_coverage'),
            completed_commands=report.get('completed_commands',{}),
            initialization=report.get('initialization'),
            experimental_training=report.get('experimental_training'),
            minimum_sweep_interval_s=report.get('minimum_sweep_interval_s'),
            footprint_refinement_trial=report.get('footprint_refinement_trial',False),
            refinement_attempts=report.get('refinement_attempts'),
            sac_updates=report.get('sac_updates',0),planned_updates=report.get('configuration',{}).get('updates'),
            collect_only_decisions=report.get('collect_only_decisions',0),
            physical_ticks_per_second=report.get('physical_ticks_per_second'),
            finished_episodes=len(report.get('episodes',[])),current_episode=report.get('current_episode'),
            performance_qualified=False,latest_checkpoint=report.get('latest_checkpoint'),
            error=report.get('error'),discarded_rollout_decisions=report.get('discarded_rollout_decisions',0),
            report_path=str(path.relative_to(repo/'outputs')),modified=path.stat().st_mtime))
    return sorted(found,key=lambda r:r['modified'],reverse=True)


def build_status(repo, active=None):
    repo = Path(repo).resolve()
    files = {name: digest(repo / name) for name in FIVE_FILES if (repo / name).is_file()}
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
        ppo_training_runs=ppo_training_runs(repo),
        ppo_comparisons=ppo_comparisons(repo),
        ppo_saved_diagnostics=ppo_saved_diagnostics(repo),
        ppo_failure_replays=ppo_failure_replays(repo),
        asmc_pd_runs=asmc_pd_runs(repo),
        asmc_comparisons=asmc_comparisons(repo),
        uncommitted=bool(git('status', '--porcelain')), processes=processes(repo) if active is None else active,
        five_behavior=dict(code_present=len(files) == len(FIVE_FILES), source_sha256=files,
            verification=verification, inventory=inventory,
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
