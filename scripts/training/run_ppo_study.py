"""Run a reviewed frozen-SAC PPO update and paired evaluation sequentially.

Uses existing CLIs. Does not resume a partial rollout, change model settings,
start a server, or infer performance qualification from a successful exit.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from autonav.io import read_json, write_json
from autonav.paths import repository_root


def verified_report(path, expected):
    report = read_json(path)
    if report.get('status') != expected:
        raise ValueError(f'{path}: expected {expected}, got {report.get("status")}')
    if not report.get('inputs_unchanged') or not report.get('sources_unchanged'):
        raise ValueError(f'{path}: execution integrity not verified')
    if expected == 'TRAINING_BUDGET_COMPLETE':
        if not report.get('sac_parameters_unchanged') or not report.get('latest_checkpoint'):
            raise ValueError('missing checkpoint or changed frozen SAC')
    return report


def optional_progress(path):
    """A transiently absent progress file must not orphan a running child."""
    try:
        return read_json(path)
    except FileNotFoundError:
        return None


def verified_completed_inputs(path, expected):
    report = verified_report(path, expected)
    for filename, digest in {**report['input_sha256'], **report['source_sha256']}.items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError('completed execution input/source changed: ' + filename)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-configuration', type=Path, required=True)
    p.add_argument('--evaluation-manifest', type=Path, required=True)
    p.add_argument('--diagnostic-plan', type=Path, required=True)
    p.add_argument('--readiness', type=Path, required=True,
                   help='reviewed train diagnostic/collection result; training waits for this file')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--continue-after-training', action='store_true',
                   help='recover failed orchestration after verified completed training; never resume a rollout')
    args = p.parse_args(argv)
    root = repository_root()
    os.chdir(root)
    output = args.output.resolve()
    phases = ('before', 'training', 'after', 'comparison', 'training_audit', 'traffic_audit', 'figures')
    runs = {name: output.parent / f'{output.name}_{name}_run' for name in phases}
    recovering = args.continue_after_training
    if not recovering and (output.exists() or output.is_symlink() or any(path.exists() or path.is_symlink() for path in runs.values())):
        p.error('all output paths must be fresh; partial runs are preserved, not resumed')
    training = read_json(args.training_configuration)
    cases = read_json(args.diagnostic_plan)
    if any(case['supplier'] != 'PPO' for case in cases['cases']):
        p.error('learned-policy comparison must use autonomous PPO cases only')
    config = root / training['evaluation_configuration']
    files = [args.training_configuration, args.evaluation_manifest, args.diagnostic_plan, config, Path(__file__)]
    recovered = None
    if recovering:
        previous = read_json(output/'progress.json')
        if previous.get('status') != 'FAILED' or previous.get('phase') != 'training':
            p.error('recovery requires a failed training-stage orchestrator')
        if (output/'recovery-progress.json').exists() or any(runs[n].exists() for n in phases[2:]):
            p.error('recovery journal and all post-training outputs must be fresh')
        for file in files[:-1]:
            if previous['input_sha256'].get(str(file.resolve())) != hashlib.sha256(file.read_bytes()).hexdigest():
                p.error('recovery configuration/cohort differs from original: ' + str(file))
        readiness_path = args.readiness.resolve()
        if (previous.get('readiness', {}).get('path') != str(readiness_path) or
                previous['readiness']['sha256'] != hashlib.sha256(readiness_path.read_bytes()).hexdigest()):
            p.error('recovery requires the original reviewed readiness evidence')
        verified_completed_inputs(runs['before']/'report.json', 'COMPLETE')
        recovered = verified_completed_inputs(runs['training']/'report.json', 'TRAINING_BUDGET_COMPLETE')
        files += [output/'progress.json', runs['before']/'report.json', runs['training']/'report.json']
    else:
        output.mkdir(parents=True)
    progress_path = output/('recovery-progress.json' if recovering else 'progress.json')
    progress = dict(scope='PPO_SEQUENTIAL_LEARNING_STUDY', status='RUNNING', pid=os.getpid(),
        started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(), phase=None,
        runs={k:str(v) for k,v in runs.items()}, commands=[],
        independent_test=False, performance_qualified=False,
        input_sha256={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    if recovering:
        progress['recovery_of'] = str(output/'progress.json')
        progress['reused_completed_phases'] = ['before', 'training']
        progress['new_training_updates'] = 0

    def record():
        progress['updated_at'] = datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        write_json(progress_path, progress)

    def execute(name, command):
        progress['phase'] = name
        log = output/(('recovery-' if recovering else '')+name+'.log')
        with log.open('x') as stream:
            child = subprocess.Popen([sys.executable, *command], stdout=stream, stderr=subprocess.STDOUT)
            progress['child_pid'] = child.pid
            progress['commands'].append(dict(phase=name, argv=[sys.executable,*command], log=str(log),pid=child.pid))
            record()
            print(name, 'START', child.pid, flush=True)
            while child.poll() is None:
                time.sleep(5)
                report_path = runs[name]/'report.json'
                r = optional_progress(report_path)
                if r is not None:
                    progress['child_progress'] = {k:r.get(k) for k in
                        ('status','physical_ticks','decisions','training_updates','elapsed_s','action_coverage')}
                record()
            progress['commands'][-1]['returncode'] = child.returncode
            record()
            if child.returncode:
                raise RuntimeError(f'{name} exited {child.returncode}; inspect {log}')
            print(name, 'COMPLETE', flush=True)

    def evaluate(name, evaluation):
        execute(name, ['scripts/evaluation/evaluate_ppo_sac.py','run',
            '--configuration',str(evaluation),'--manifest',str(args.evaluation_manifest),
            '--diagnostic-plan',str(args.diagnostic_plan),'--output',str(runs[name])])
        return verified_report(runs[name]/'report.json','COMPLETE')

    record()
    try:
        if recovered is None:
            evaluate('before',config)
            progress['phase']='waiting_for_readiness';record()
            while not args.readiness.exists():
                time.sleep(5)
                record()
            readiness=read_json(args.readiness)
            if readiness.get('status')!='READY_FOR_LIMITED_TRAINING':
                raise ValueError('train diagnostics/collection not qualified: '+str(readiness.get('status')))
            for path,expected in readiness['input_sha256'].items():
                if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
                    raise ValueError('readiness evidence changed: '+path)
            progress['readiness']=dict(path=str(args.readiness.resolve()),
                sha256=hashlib.sha256(args.readiness.read_bytes()).hexdigest())
            execute('training',['scripts/training/train_ppo_sac.py','train',
                '--configuration',str(args.training_configuration),'--output',str(runs['training'])])
            trained = verified_report(runs['training']/'report.json','TRAINING_BUDGET_COMPLETE')
        else:
            trained = recovered
        evaluate('after',Path(trained['latest_checkpoint'])/'evaluation.json')
        execute('comparison',['scripts/diagnostics/compare_ppo_sac_reports.py',
            '--left',str(runs['before']),'--right',str(runs['after']),
            '--output',str(runs['comparison'])])
        execute('training_audit',['scripts/diagnostics/analyze_ppo_training.py',
            '--training-run',str(runs['training']),'--output',str(runs['training_audit'])])
        execute('traffic_audit',['scripts/diagnostics/analyze_reactive_traffic.py',
            '--runs',str(runs['training']),str(runs['before']),str(runs['after']),
            '--output',str(runs['traffic_audit']/'report.json')])
        execute('figures',['scripts/visualization/prepare_ppo_comparison_figures.py',
            '--paired',str(runs['comparison']/'report.json'),'--output',str(runs['figures'])])
        comparison=read_json(runs['comparison']/'report.json')
        progress.update(status='COMPLETE',comparison=comparison['by_supplier'],
            comparable=comparison['comparable'],comparison_reasons=comparison['reasons'],
            latest_checkpoint=trained['latest_checkpoint'],phase='finished')
    except BaseException as exc:
        progress.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=repr(exc))
        raise
    finally:
        progress['finished_at']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        record()
    print(progress['status'],progress_path,flush=True)


if __name__ == '__main__':
    main()
