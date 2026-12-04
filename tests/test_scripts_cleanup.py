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







def test_report_calculations_do_not_initialize_learning_runtime(tmp_path):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, '-B', '-c',
        'import sys; from autonav.evaluation.sac.report_metrics import summarize,curve; '
        'import scripts.web.sac_dashboard_data; import scripts.web.sac_five_behavior_dashboard; '
        'assert not any(n in sys.modules for n in ("jax", "tensorflow", "numpy")); '
        'assert summarize([])["episodes"] == 0'], env=env, cwd=tmp_path, check=True)


def test_training_and_visualization_do_not_import_web_adapters():
    paths = []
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
