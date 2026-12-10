import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from autonav import catalog
from scripts import __main__ as commands


def fixture(tmp_path):
    (tmp_path/'experiments').mkdir()
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/example.json').write_text('{}')
    data = dict(schema_version=1, records=[dict(id='example', label='Example',
        classification='CURRENT_HANDOFF', scope='fixture', artifacts=[dict(
            path='configs/example.json', storage='repository', role='configuration',
            sha256=hashlib.sha256(b'{}').hexdigest()), dict(path='outputs/model',
            storage='local', role='model', sha256=hashlib.sha256(b'model').hexdigest())])])
    (tmp_path/'experiments/catalog.json').write_text(json.dumps(data))
    return data


def test_missing_local_data_is_distinct_from_corruption_and_strict_availability(tmp_path):
    data=fixture(tmp_path)
    assert catalog.verify(tmp_path,data['records'])['status']=='FILES_VERIFIED'
    assert catalog.verify(tmp_path,data['records'])['local_missing']==1
    assert catalog.verify(tmp_path,data['records'],True)['status']=='FAILED'
    (tmp_path/'outputs').mkdir();(tmp_path/'outputs/model').write_bytes(b'model')
    assert catalog.verify(tmp_path,data['records'],True)['status']=='FILES_VERIFIED'
    (tmp_path/'outputs/model').write_bytes(b'changed')
    assert catalog.verify(tmp_path,data['records'])['status']=='FAILED'
    assert (tmp_path/'outputs/model').read_bytes()==b'changed'  # no repair/rewrite
    (tmp_path/'configs/example.json').unlink()
    assert catalog.verify(tmp_path,data['records'])['artifacts'][0]['status']=='MISSING'


@pytest.mark.parametrize('path',['../outside','/tmp/outside'])
def test_catalog_rejects_paths_outside_checkout(tmp_path,path):
    data=fixture(tmp_path);data['records'][0]['artifacts'][0]['path']=path
    (tmp_path/'experiments/catalog.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='relative'):
        catalog.load_catalog(tmp_path)


def test_catalog_rejects_symlink_escape_and_duplicate_ids(tmp_path):
    data=fixture(tmp_path)
    (tmp_path/'escape').symlink_to(tmp_path.parent,target_is_directory=True)
    with pytest.raises(ValueError,match='escapes'):
        catalog.contained(tmp_path,'escape/outside')
    data['records']*=2
    (tmp_path/'experiments/catalog.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='duplicate'):
        catalog.load_catalog(tmp_path)


def test_unknown_record_does_not_silently_verify_every_record(tmp_path):
    with pytest.raises(ValueError,match='unknown'):
        catalog.select_records(fixture(tmp_path),'typo')


def test_dashboard_catalog_presence_does_not_claim_hash_or_performance_verification(tmp_path):
    assert catalog.summary(tmp_path)['status']=='UNAVAILABLE'
    fixture(tmp_path);summary=catalog.summary(tmp_path)
    assert summary['status']=='AVAILABLE' and summary['verified'] is False
    assert summary['current']==[dict(id='example',label='Example')]


def test_dispatch_preserves_arguments_and_replaces_process(monkeypatch,tmp_path):
    entry=tmp_path/commands.COMMANDS['sac'][0];entry.parent.mkdir(parents=True);entry.write_text('')
    monkeypatch.setattr(commands,'repository_root',lambda:tmp_path)
    calls=[];monkeypatch.setattr(os,'execv',lambda program,argv:calls.append((program,argv)))
    tail=['status','--output','outputs/a folder; literal $value']
    commands.main(['sac',*tail])
    assert calls==[(sys.executable,[sys.executable,str(entry),*tail])]


def test_dispatch_unknown_command_never_executes(monkeypatch):
    monkeypatch.setattr(os,'execv',lambda *args:pytest.fail('unexpected execution'))
    with pytest.raises(SystemExit):commands.main(['not-a-command'])


def test_unified_help_matches_canonical_cli_and_does_not_load_numerical_runtime():
    root=catalog.repository_root()
    old=subprocess.check_output([sys.executable,str(root/commands.COMMANDS['sac'][0]),'--help'],text=True)
    new=subprocess.check_output([sys.executable,'-m','scripts','sac','--help'],text=True)
    assert old==new
    subprocess.run([sys.executable,'-c',
        'import scripts.__main__,scripts.project_catalog,sys; '
        'assert not any(n in sys.modules for n in ("jax","tensorflow","torch"))'],check=True)


def test_curated_repository_artifacts_and_inventory_cover_all_configs():
    root=catalog.repository_root();data=catalog.load_catalog(root)
    records=[dict(r,artifacts=[a for a in r['artifacts'] if a['storage']=='repository']) for r in data['records']]
    assert catalog.verify(root,records)['status']=='FILES_VERIFIED'
    inventory=json.loads((root/'experiments/inventory.json').read_text())
    expected={str(p.relative_to(root)) for p in (root/'configs').rglob('*') if p.suffix in ('.json','.yaml','.yml')}
    assert {c['path'] for c in inventory['configurations']}==expected
    for config in inventory['configurations']:
        assert hashlib.sha256((root/config['path']).read_bytes()).hexdigest()==config['sha256']


def test_git_artifacts_verify_immutable_bytes_without_recreating_retired_config(tmp_path):
    data=fixture(tmp_path)
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    subprocess.run(['git','-C',str(tmp_path),'add','configs/example.json'],check=True)
    subprocess.run(['git','-C',str(tmp_path),'-c','user.name=Test','-c','user.email=test@example.invalid',
                    'commit','-qm','frozen config'],check=True)
    commit=subprocess.check_output(['git','-C',str(tmp_path),'rev-parse','HEAD'],text=True).strip()
    artifact=data['records'][0]['artifacts'][0]
    artifact.update(storage='git',source_commit=commit)
    (tmp_path/'configs/example.json').unlink()
    records=[dict(data['records'][0],artifacts=[artifact])]
    assert catalog.verify(tmp_path,records)['status']=='FILES_VERIFIED'
    assert not (tmp_path/'configs/example.json').exists()
    artifact['sha256']='0'*64
    assert catalog.verify(tmp_path,records)['status']=='FAILED'


def test_current_configuration_is_separate_from_historical_artifact_bytes(tmp_path):
    data = fixture(tmp_path)
    data['records'][0]['runtime'] = dict(configuration='configs/current.json')
    data['records'][0]['artifacts'][0]['path'] = 'configs/retired.json'
    configs = [dict(path='configs/current.json', configuration_references=['configs/environment.json']),
               dict(path='configs/environment.json', configuration_references=[]),
               dict(path='configs/optional.json', configuration_references=[])]
    (tmp_path/'experiments/inventory.json').write_text(json.dumps(dict(configurations=configs, scripts=[])))
    selected = catalog.current_inventory(tmp_path, data)
    assert {c['path'] for c in selected['configurations']} == {'configs/current.json', 'configs/environment.json'}
    (tmp_path/'experiments/catalog.json').write_text(json.dumps(data))
    assert catalog.summary(tmp_path)['evaluation_configuration'] == 'configs/current.json'
    data['records'][0]['runtime']['configuration'] = 'configs/missing.json'
    with pytest.raises(ValueError, match='current configuration missing'):
        catalog.current_inventory(tmp_path, data)
