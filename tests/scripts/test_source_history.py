"""Source retirement must remain reversible without executing old experiments."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from autonav import catalog
from scripts import project_catalog as catalog_cli


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def history(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    original = root / 'scripts/old.py'
    original.parent.mkdir()
    original.write_bytes(b'# committed source; do not execute\n')
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'source baseline'], check=True)
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    archive = root / 'outputs/source.tar.gz'
    archive.parent.mkdir()
    payload = b'# uncommitted relocated source; do not execute\n'
    with tarfile.open(archive, 'w:gz') as tar:
        entry = tarfile.TarInfo('scripts/diagnostics/old.py')
        entry.size = len(payload)
        tar.addfile(entry, io.BytesIO(payload))
    record = dict(id='past', source_commit=commit,
                  snapshot=dict(path='outputs/source.tar.gz', sha256=digest(archive.read_bytes())),
                  files=[dict(path='scripts/diagnostics/old.py', git_path='scripts/old.py',
                              sha256=digest(payload), git_sha256=digest(original.read_bytes()))])
    (root / 'experiments').mkdir()
    (root / 'experiments/historical.json').write_text(json.dumps(dict(schema_version=1, records=[record])))
    original.unlink()
    return root, record


@pytest.mark.parametrize('snapshot', [False, True])
def test_deleted_source_restores_exact_layout_without_execution(history, tmp_path, snapshot):
    root, record = history
    destination = tmp_path / 'restored'
    result = catalog.restore_history(root, record, destination, snapshot)
    item = record['files'][0]
    path, checksum = ('path', 'sha256') if snapshot else ('git_path', 'git_sha256')
    assert digest((destination / item[path]).read_bytes()) == item[checksum]
    assert result['executed'] is result['model_compatibility_verified'] is False
    assert not (root / 'scripts/old.py').exists()
    before = (destination / item[path]).read_bytes()
    with pytest.raises(FileExistsError):
        catalog.restore_history(root, record, destination, snapshot)
    assert (destination / item[path]).read_bytes() == before


def test_git_recovery_survives_missing_local_snapshot_and_detects_corruption(history, tmp_path):
    root, record = history
    archive = root / record['snapshot']['path']
    archive.unlink()
    result = catalog.verify_history(root, [record])
    assert result['status'] == 'SOURCE_BYTES_VERIFIED' and result['local_missing'] == 1
    assert catalog.verify_history(root, [record], True)['status'] == 'FAILED'
    assert catalog.restore_history(root, record, tmp_path / 'from-git')['status'] == 'SOURCE_RESTORED'
    record['files'][0]['git_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='checksum'):
        catalog.restore_history(root, record, tmp_path / 'corrupt-git')
    assert not (tmp_path / 'corrupt-git').exists()


def test_corrupt_snapshot_rejected_before_output_creation(history, tmp_path):
    root, record = history
    (root / record['snapshot']['path']).write_bytes(b'corruption')
    with pytest.raises(ValueError, match='checksum'):
        catalog.restore_history(root, record, tmp_path / 'result', True)
    assert not (tmp_path / 'result').exists()


@pytest.mark.parametrize('kind', ['traversal', 'absolute', 'symlink', 'duplicate'])
def test_even_checksummed_unsafe_archives_are_rejected(history, tmp_path, kind):
    root, record = history
    archive = root / record['snapshot']['path']
    with tarfile.open(archive, 'w:gz') as tar:
        name = '../escape' if kind == 'traversal' else '/absolute' if kind == 'absolute' else 'link'
        entry = tarfile.TarInfo(name)
        if kind == 'symlink':
            entry.type = tarfile.SYMTYPE
            entry.linkname = '../outside'
        tar.addfile(entry, io.BytesIO(b''))
        if kind == 'duplicate':
            tar.addfile(entry, io.BytesIO(b''))
    record['snapshot']['sha256'] = digest(archive.read_bytes())
    with pytest.raises(ValueError):
        catalog.restore_history(root, record, tmp_path / 'result', True)
    assert not (tmp_path / 'result').exists()
    assert not (tmp_path / 'escape').exists()


def test_history_rejects_ambiguous_or_unsafe_revisions(history):
    root, record = history
    record['source_commit'] = '--all'
    (root / 'experiments/historical.json').write_text(json.dumps(dict(schema_version=1, records=[record])))
    with pytest.raises(ValueError, match='commit SHA'):
        catalog.load_history(root)


def test_default_inventory_follows_current_config_dependencies_not_all_indexed_models(tmp_path):
    (tmp_path / 'experiments').mkdir()
    configs = [dict(path='configs/current.json', configuration_references=['configs/shared.json']),
               dict(path='configs/shared.json', configuration_references=[]),
               dict(path='configs/past.json', configuration_references=[])]
    scripts = [dict(path='scripts/run.py', classification='COMMON_ENTRYPOINT'),
               dict(path='scripts/comparison.py', classification='RESEARCH_ENTRYPOINT')]
    all_data = dict(configurations=configs, scripts=scripts)
    (tmp_path / 'experiments/inventory.json').write_text(json.dumps(all_data))
    records = dict(records=[dict(classification='CURRENT_HANDOFF', artifacts=[dict(path='configs/current.json')]),
                            dict(classification='HISTORICAL', artifacts=[dict(path='configs/past.json')])])
    selected = catalog.current_inventory(tmp_path, records)
    assert {c['path'] for c in selected['configurations']} == {'configs/current.json', 'configs/shared.json'}
    assert selected['scripts'] == scripts[:1] and selected['performance_qualified'] is False
    assert catalog.current_inventory(tmp_path, records, True) == all_data


def test_restore_cli_requires_explicit_destination_and_rejects_existing_paths(history, tmp_path, monkeypatch, capsys):
    root, _ = history
    monkeypatch.setattr(catalog_cli, 'repository_root', lambda: root)
    with pytest.raises(SystemExit):
        catalog_cli.main(['restore', 'past'])
    assert catalog_cli.main(['restore', 'past', '--output', str(tmp_path / 'result')]) == 0
    assert 'SOURCE_RESTORED' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        catalog_cli.main(['restore', 'past', '--output', str(tmp_path / 'result')])
