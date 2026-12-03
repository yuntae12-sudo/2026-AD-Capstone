"""Guard the inference and execution boundaries introduced in Phase 2."""
import ast
import importlib
import subprocess
import sys

import pytest

from autonav.paths import repository_root
from autonav.provenance import sac_source_paths


def test_package_does_not_import_cli_scripts():
    violations = []
    for path in (repository_root() / 'src/autonav').rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                       else [n.name for n in node.names] if isinstance(node, ast.Import) else [])
            if any(m == 'scripts' or m.startswith('scripts.') for m in modules):
                violations.append((str(path), node.lineno))
    assert violations == []


@pytest.mark.parametrize('module', [
    'autonav.planning.sac.inference',
    'autonav.decision.ppo.its_merge.policy',
])
def test_inference_import_does_not_initialize_training_or_cli(module):
    subprocess.run([sys.executable, '-c',
        'import importlib,sys; importlib.import_module(sys.argv[1]); '
        'assert not [n for n in sys.modules if n.startswith(("autonav.training.", "scripts."))] ',
        module], check=True)


@pytest.mark.parametrize('old,new,symbol', [
    ('autonav.environment.womd_control.control', 'autonav.contracts.control', 'Ego'),
    ('autonav.environment.womd_control.control', 'autonav.control.pd', 'pd_control'),
    ('autonav.environment.womd_control.control', 'autonav.planning.trajectory', 'Trajectory'),
    ('autonav.environment.womd_control.control', 'autonav.safety.trajectory', 'check_trajectory'),
    ('autonav.training.sac.policy', 'autonav.planning.sac.policy', 'Policy'),
    ('autonav.decision.ppo.its_merge.state', 'autonav.training.ppo.state', 'PPOTrainingState'),
    ('scripts.sac_diagnostic_actor', 'autonav.planning.sac.actor_factory', 'diagnostic_actor'),
    ('scripts.sac_residual_speed_trial', 'autonav.planning.references.sac_residual_speed', 'ResidualSpeedBudget'),
])
def test_compatibility_exports_share_implementation_and_class_identity(old, new, symbol):
    assert getattr(importlib.import_module(old), symbol) is getattr(importlib.import_module(new), symbol)


def test_source_fingerprint_includes_every_separated_runtime_responsibility():
    root = repository_root()
    paths = {str(p.relative_to(root)) for p in sac_source_paths(root)}
    required = {
        'contracts/control.py', 'control/pd.py', 'control/vehicle_model.py',
        'planning/trajectory.py', 'planning/interpolation.py', 'safety/trajectory.py',
        'planning/sac/policy.py', 'planning/sac/networks.py', 'planning/sac/actor_factory.py',
        'planning/sac/critic_factory.py', 'planning/sac/physical_critic.py',
        'planning/fan/configuration.py', 'planning/references/registry.py',
        'scenarios/road_geometry.py', 'scenarios/five_behavior_manifest.py',
        'scenarios/supplemental_evaluation.py', 'training/sac/provenance.py',
        'evaluation/sac/metrics.py', 'evaluation/sac/five_behavior.py', 'io.py', 'provenance.py',
    }
    assert {'src/autonav/' + p for p in required} <= paths
