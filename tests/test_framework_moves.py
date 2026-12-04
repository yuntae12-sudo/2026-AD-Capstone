"""Protect canonical imports, CLI arguments and provenance after wrapper retirement."""
import importlib
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from autonav.paths import entrypoint_paths, repository_root

ROOT = repository_root()
MOVES = json.loads((ROOT / 'docs/architecture/framework-file-moves-20261204.json').read_text())['code_moves']


def module(path):
    return path.removeprefix('src/').removesuffix('.py').replace('/', '.')


@pytest.mark.parametrize('move', MOVES, ids=lambda move: Path(move['old']).stem)
def test_canonical_module_is_the_implementation(move):
    current = importlib.import_module(module(move['new']))
    assert not (ROOT / move['old']).exists()
    assert current.__spec__.name == module(move['new'])
    assert Path(current.__file__).resolve() == ROOT / move['new']


@pytest.mark.parametrize('name', ['diagnose_sac_replanning.py', 'build_womd_scenario_proto_locator.py',
                                 'prepare_sac_five_behavior_trace.py', 'publish_sac_policy_comparison.py'])
def test_moved_cli_preserves_help_outside_checkout(tmp_path, name):
    move = next(m for m in MOVES if Path(m['old']).name == name)
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    for relative in (move['new'],):
        result = subprocess.run([sys.executable, str(ROOT / relative), '--help'], cwd=tmp_path,
                                env=env, capture_output=True, text=True, check=True)
        assert 'usage:' in result.stdout
        assert '--help' in result.stdout


def test_dashboard_matches_canonical_evaluation_path_only_in_checkout(tmp_path):
    paths = entrypoint_paths(ROOT, 'evaluate_sac_models.py')
    assert ROOT / 'scripts/evaluation/evaluate_sac_models.py' in paths
    assert ROOT / 'scripts/evaluate_sac_models.py' in paths
    assert tmp_path / 'scripts/evaluation/evaluate_sac_models.py' not in paths


def test_locator_default_resumes_relocated_progress():
    from scripts.dataset.build_womd_scenario_proto_locator import parse_args
    args = parse_args(['--split', 'validation'])
    assert args.progress_file == 'outputs/merge_v2_locator/scan_20260922_20260924/womd_proto_scan_progress.jsonl'


def test_core_package_has_no_direct_cli_dependency():
    for path in (ROOT / 'src/autonav').rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n == 'scripts' or n.startswith('scripts.') for n in names), path


def test_legacy_summary_export_preserves_function_identity():
    from scripts.training.sac_experiment_runtime import summarize_episodes as old
    from autonav.evaluation.sac.legacy_metrics import summarize_episodes as current
    assert old is current
