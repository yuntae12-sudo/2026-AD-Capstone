"""Executable paths and source fingerprints after research script relocation."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

from autonav.paths import entrypoint_paths, repository_root, script_path

ROOT = repository_root()


@pytest.mark.parametrize('relative', [
    'scripts/diagnostics/diagnose_sac_online_updates.py',
    'scripts/training/sac_experiment.py',
    'scripts/evaluation/validate_sac_exploration.py',
    'scripts/dataset/revalidate_sac_manifest.py',
    'scripts/web/observe_sac_five_behavior_timing.py',
])
def test_relocated_command_help_works_outside_checkout(relative, tmp_path):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-B', str(ROOT / relative), '--help'],
                            cwd=tmp_path, env=env, capture_output=True, text=True,
                            check=True, timeout=60)
    assert 'usage:' in result.stdout
    assert not list(tmp_path.iterdir())


def test_canonical_process_discovery_is_limited_to_the_checkout(tmp_path):
    name = 'run_sac_online.py'
    canonical = ROOT / 'scripts/training' / name
    assert script_path(ROOT, name) == canonical
    assert canonical in entrypoint_paths(ROOT, name)
    assert tmp_path / 'scripts/training' / name not in entrypoint_paths(ROOT, name)


def test_sibling_python_fingerprints_resolve_to_real_files():
    # A successful import alone does not exercise source-file hashing branches.
    for path in (ROOT / 'scripts').rglob('*.py'):
        text = path.read_text()
        for node in ast.walk(ast.parse(text)):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'with_name' and len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.endswith('.py')):
                continue
            if '__file__' in ast.get_source_segment(text, node.func.value):
                assert path.with_name(node.args[0].value).is_file(), (path, node.args[0].value)
