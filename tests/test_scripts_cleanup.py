"""Contracts at the new shared-runtime, report and legacy-import boundaries."""
import ast
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from autonav.paths import repository_root

ROOT = repository_root()



def test_evaluation_cli_adds_runner_provenance_without_changing_arguments(monkeypatch):
    from scripts.training import sac_experiment_runtime as runner
    calls = []
    monkeypatch.setattr(runner, 'runner_hash', lambda: 'runner-fingerprint')
    monkeypatch.setattr(runner, 'evaluate_legacy', lambda *args, **kwargs: calls.append((args, kwargs)))
    runner.evaluate('manifest', 'output', 'policy', smoke=True, training_evidence={'original': True})
    assert calls == [(('manifest', 'output', 'policy'), dict(
        runner_sha256='runner-fingerprint', smoke=True, training_evidence={'original': True}))]


@pytest.mark.parametrize('changed', ['src/autonav/evaluation/sac/legacy_runtime.py',
                                    'src/autonav/planning/sac/legacy_inference.py',
                                    'scripts/training/sac_experiment_runtime.py'])
def test_runner_fingerprint_covers_real_implementations(tmp_path, monkeypatch, changed):
    from scripts.training import sac_experiment_runtime as runner
    names = ('scripts/training/sac_experiment_runtime.py', 'scripts/training/run_sac_online.py',
             'scripts/evaluation/evaluate_sac_models.py', 'scripts/training/pure_sac_protocol.py',
             'src/autonav/evaluation/sac/legacy_runtime.py',
             'src/autonav/evaluation/sac/legacy_metrics.py',
             'src/autonav/planning/sac/legacy_inference.py', 'configs/experiments/pure_sac_v1.json')
    for name in names:
        dest = tmp_path/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, dest)
    monkeypatch.setattr(runner, 'repository_root', lambda: tmp_path)
    before = runner.runner_hash()
    with (tmp_path/changed).open('a') as stream:
        stream.write('\n# modified implementation\n')
    assert runner.runner_hash() != before


def test_report_calculations_do_not_initialize_learning_runtime(tmp_path):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, '-B', '-c',
        'import sys; from autonav.evaluation.sac.report_metrics import summarize,curve; '
        'import scripts.web.sac_dashboard_data; import scripts.web.sac_five_behavior_dashboard; '
        'assert not any(n in sys.modules for n in ("jax", "tensorflow", "numpy")); '
        'assert summarize([])["episodes"] == 0'], env=env, cwd=tmp_path, check=True)


def test_training_and_visualization_do_not_import_web_adapters():
    paths = [ROOT/'scripts/training/sac_experiment.py']
    for folder in ('training', 'visualization'):
        paths.extend((ROOT/'scripts'/folder).rglob('*.py'))
    for p in paths:
        for n in ast.walk(ast.parse(p.read_text())):
            names = ([a.name for a in n.names] if isinstance(n, ast.Import)
                     else [n.module or ''] if isinstance(n, ast.ImportFrom) else [])
            assert not any(name.startswith('scripts.web.') for name in names), p


def test_web_report_modules_no_longer_import_each_other_both_ways():
    p = ROOT/'scripts/web/sac_five_behavior_dashboard.py'
    imports = [n.module for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.ImportFrom)]
    assert 'scripts.web.sac_dashboard_data' not in imports
