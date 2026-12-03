"""Executable boundaries introduced by the Phase 1 layout change."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from autonav.paths import repository_root, entrypoint_paths
from scripts.compat.legacy_runtime import prepare, prepare_checkpoint


def test_editable_import_and_cli_outside_checkout(tmp_path):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-c',
        'from autonav.paths import repository_root; from autonav.contracts.planning import Maneuver; '
        'from src.contracts.planning import Maneuver as OldManeuver; '
        'assert OldManeuver is Maneuver; print(repository_root()); print(len(Maneuver))'], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=True)
    assert str(repository_root()) in result.stdout
    assert result.stdout.rstrip().endswith('5')
    for relative in ('scripts/train_sac_five_behavior.py', 'scripts/training/train_sac_five_behavior.py'):
        result = subprocess.run([sys.executable, str(repository_root()/relative), '--help'],
                                cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
        assert 'resume' in result.stdout and 'evaluate' in result.stdout


def test_legacy_imports_share_class_and_module_identity():
    for old, new in [('src.contracts.planning', 'autonav.contracts.planning'),
                     ('src.environment.womd_control.control', 'autonav.environment.womd_control.control'),
                     ('src.planning.sac_pd_reference_v37', 'autonav.planning.references.sac_pd_reference_v37')]:
        original = importlib.import_module(new)
        assert importlib.import_module(old) is original
        assert original.__spec__.name == new


def test_importing_package_does_not_initialize_jax():
    subprocess.run([sys.executable, '-c',
        'import sys, autonav; from autonav.paths import repository_root; '
        'assert "jax" not in sys.modules; assert "tensorflow" not in sys.modules'], check=True)


def test_old_ppo_package_does_not_overwrite_new_parent_package():
    subprocess.run([sys.executable, '-c',
        'import importlib; old=importlib.import_module("src.policies.ppo.networks"); '
        'from autonav.decision import ppo; '
        'assert ppo.__name__ == "autonav.decision.ppo"; '
        'assert old is importlib.import_module("autonav.decision.ppo.its_merge.networks")'], check=True)


def test_original_source_restore_rejects_tampering(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path/'scripts').mkdir()
    (tmp_path/'scripts/example.py').write_text('print("original")\n')
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/example.json').write_text('{}\n')
    (tmp_path/'data').mkdir()
    (tmp_path/'data/frozen.json').write_text('{"frozen": true}\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Layout test',
                    '-c', 'user.email=layout@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    (tmp_path/'data/local-locator.csv').write_text('scene,path\n')
    snapshot, commit = prepare(tmp_path, 'HEAD')
    assert not (snapshot/'data/frozen.json').is_symlink()
    assert (snapshot/'data/local-locator.csv').resolve() == tmp_path/'data/local-locator.csv'
    assert subprocess.check_output(['git', '-C', str(snapshot), 'rev-parse', 'HEAD']).decode().strip() == commit
    assert (snapshot/'outputs').resolve() == tmp_path/'outputs'
    assert (snapshot/'scripts/example.py').read_text() == 'print("original")\n'
    (snapshot/'scripts/example.py').write_text('print("changed")\n')
    with pytest.raises(ValueError, match='original source changed'):
        prepare(tmp_path, commit)


def test_version_sources_cover_relocated_reference_helpers(tmp_path):
    from autonav.training.sac.runtime import versions
    manifest = tmp_path/'manifest.json'
    manifest.write_text('{}')
    # Independent reconstruction of the original hash algorithm at new paths.
    root = repository_root()
    paths = [root/'src/autonav'/name for name in ('paths.py', 'io.py', 'provenance.py')]
    for folder in ('contracts', 'scenarios', 'environment/womd_control', 'environment/five_behavior',
                   'training/sac', 'planning', 'control', 'safety', 'evaluation/sac'):
        paths.extend((root/'src/autonav'/folder).rglob('*.py'))
    assert root/'src/autonav/planning/references/sac_pd_reference_v37.py' in paths
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(str(p.relative_to(root)).encode()+b'\0'+p.read_bytes())
    assert versions(manifest)['code_sha256'] == digest.hexdigest()


def test_checkpoint_source_reconstruction_requires_exact_bytes(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    source = tmp_path/'src/planning'
    source.mkdir(parents=True)
    (source/'reference.py').write_text('current = True\n')
    (source/'later.py').write_text('added_after_training = True\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Layout test',
                    '-c', 'user.email=layout@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    old = b'original = True\n'
    checkpoint = tmp_path/'outputs/checkpoint'
    checkpoint.mkdir(parents=True)
    metadata = json.dumps(dict(versions=dict(runner='five_behavior_joint_v1',
        source_sha256={'src/planning/reference.py':hashlib.sha256(old).hexdigest()})))
    (checkpoint/'manifest.json').write_text(metadata)
    with pytest.raises(ValueError, match='exact archived source required'):
        prepare_checkpoint(tmp_path, checkpoint, revision='HEAD')
    archive = tmp_path/'archive/src/planning'
    archive.mkdir(parents=True)
    (archive/'reference.py').write_bytes(old)
    snapshot, _ = prepare_checkpoint(tmp_path, checkpoint, tmp_path/'archive', 'HEAD')
    assert (snapshot/'src/planning/reference.py').read_bytes() == old
    assert not (snapshot/'src/planning/later.py').exists()
    assert (source/'later.py').exists()
    assert (source/'reference.py').read_text() == 'current = True\n'
    assert (checkpoint/'manifest.json').read_text() == metadata
    prepare_checkpoint(tmp_path, checkpoint, revision='HEAD')
    (snapshot/'src/planning/extra.py').write_text('unexpected = True\n')
    with pytest.raises(ValueError, match='file set mismatch'):
        prepare_checkpoint(tmp_path, checkpoint, revision='HEAD')
    (snapshot/'src/planning/extra.py').unlink()
    (snapshot/'src/planning/reference.py').write_text('tampered = True\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        prepare_checkpoint(tmp_path, checkpoint, revision='HEAD')


def test_packaged_historical_runtime_uses_frozen_imports_and_configs(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    for folder in ('src/autonav', 'scripts', 'configs/contracts'):
        (tmp_path/folder).mkdir(parents=True)
    (tmp_path/'requirements.txt').write_text('')
    config = tmp_path/'configs/contracts/planning_v3.json'
    config.write_text('{"frozen": true}')
    (tmp_path/'src/autonav/__init__.py').write_text('SOURCE = "historical"\n')
    (tmp_path/'scripts/probe.py').write_text(
        'import autonav,json,os\nfrom pathlib import Path\n'
        'assert autonav.SOURCE == "historical"\n'
        'root=Path(os.environ["AUTONAV_PROJECT_ROOT"])\n'
        'assert json.loads((root/"configs/contracts/planning_v3.json").read_text())["frozen"]\n'
        'assert Path(autonav.__file__).is_relative_to(root)\nprint("FROZEN_RUNTIME_OK")\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Layout test',
                    '-c', 'user.email=layout@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    config.write_text('{"frozen": false}')
    env = dict(os.environ, AUTONAV_PROJECT_ROOT=str(tmp_path))
    result = subprocess.run([sys.executable, str(repository_root()/'scripts/compat/legacy_runtime.py'),
        '--source-ref', 'HEAD', '--entry', 'scripts/probe.py'], cwd=tmp_path,
        env=env, text=True, capture_output=True, check=True)
    assert 'FROZEN_RUNTIME_OK' in result.stdout
    assert json.loads(config.read_text()) == {'frozen': False}


@pytest.mark.parametrize('relative', ['scripts/train_sac_five_behavior.py',
                                    'scripts/training/train_sac_five_behavior.py'])
def test_dashboard_process_identity_accepts_both_entrypoints(monkeypatch, tmp_path, relative):
    from scripts import sac_five_behavior_dashboard as dashboard
    root = repository_root()
    monkeypatch.setattr(dashboard, 'process_info', lambda pid: dict(
        state='S', start='123', cwd=root,
        argv=['python', relative, 'evaluate', '--output', str(tmp_path)]))
    assert dashboard.process_matches(dict(pid=42, process_start_ticks='123'), tmp_path)
    assert not dashboard.process_matches(dict(pid=42, process_start_ticks='124'), tmp_path)
    assert not dashboard.process_matches(dict(pid=42, process_start_ticks='123'), tmp_path/'other')
    assert (tmp_path/'scripts/train_sac_five_behavior.py') not in entrypoint_paths(root, 'train_sac_five_behavior.py')
