#!/usr/bin/env python3
"""Explicit, hash-pinned stationary-rear bugfix checkpoint migration; no learning.

Only two audited source changes are allowed. Model/optimizer bytes, replay NPY
members, counters and RNG stay unchanged. Originals are never rewritten.
"""
from autonav.paths import repository_root
import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
import numpy as np

ROOT=repository_root()

PATCHES={
    'src/autonav/environment/five_behavior/mapped_rear.py':(
        '7c74fbe30df8ea149b9df767709dc89c0e90875be8387c890208aee9e3b6da5a',
        '8c3bed5671d12b6a061e26ee37a26ccfd7aad3a7c3e259d4831b5ef703854cfa'),
    'src/autonav/environment/five_behavior/reactive_rear.py':(
        '7851b5e7ea49e4c92c3cb519aa1b60ff68be41468fc83e8925755af571af9d16',
        'ce0a6a5b656d14f17c056e00c4f3b35d03c03ce112a21e079d74a6c16aa6deff'),
}


def digest(path):
    with Path(path).open('rb') as f: return stream_digest(f)


def stream_digest(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def validate_delta(old,new):
    expected=copy.deepcopy(old)
    for path,(before,after) in PATCHES.items():
        if expected.get('source_sha256',{}).get(path)!=before:
            raise ValueError('unrecognized source version: '+path)
        expected['source_sha256'][path]=after
    if expected!=new:
        raise ValueError('only the pinned stationary-rear source changes may migrate')


def migrate(source,target,versions):
    source,target=Path(source).resolve(),Path(target).resolve()
    if target.exists():raise FileExistsError(target)
    original=json.loads((source/'manifest.json').read_text())
    validate_delta(original['versions'],versions)
    if not original['episode_boundary']:raise ValueError('episode boundary required')
    if set(original['hashes'])!={'learner.msgpack','replay.npz'}:
        raise ValueError('unexpected checkpoint files')
    for name,expected in original['hashes'].items():
        if digest(source/name)!=expected:raise ValueError('source checksum mismatch: '+name)
    with np.load(source/'replay.npz',allow_pickle=False) as a:
        metadata=json.loads(str(a['metadata']))
    if metadata['versions']!=original['versions']:raise ValueError('replay version mismatch')
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=target.name+'-',dir=target.parent))
    try:
        shutil.copyfile(source/'learner.msgpack',temp/'learner.msgpack')
        updated=copy.deepcopy(metadata);updated['versions']=versions
        payload=io.BytesIO();np.save(payload,np.array(json.dumps(updated)),allow_pickle=False)
        with zipfile.ZipFile(source/'replay.npz') as src,zipfile.ZipFile(temp/'replay.npz','w') as dst:
            names=src.namelist()
            if len(set(names))!=len(names) or names.count('metadata.npy')!=1:
                raise ValueError('ambiguous replay members')
            for name in names:
                if name=='metadata.npy':dst.writestr(name,payload.getvalue())
                else:
                    with src.open(name) as i,dst.open(name,'w',force_zip64=True) as o:shutil.copyfileobj(i,o,1024*1024)
        member_hashes={}
        with zipfile.ZipFile(source/'replay.npz') as a,zipfile.ZipFile(temp/'replay.npz') as b:
            for name in names:
                if name=='metadata.npy':continue
                with a.open(name) as x,b.open(name) as y:
                    h=stream_digest(x)
                    if h!=stream_digest(y):raise ValueError('replay content changed: '+name)
                    member_hashes[name]=h
        if digest(temp/'learner.msgpack')!=original['hashes']['learner.msgpack']:
            raise ValueError('learner bytes changed')
        audit=dict(kind='stationary_rear_bugfix_v1',source=str(source),
            source_manifest_sha256=digest(source/'manifest.json'),source_versions=original['versions'],
            source_hashes=original['hashes'],source_changes=PATCHES,
            replay_member_sha256=member_hashes,model_optimizer_arrays_counters_rng_unchanged=True,
            note='Past transitions retain their original provenance here; new transitions use the fixed source. No reward/checker/config/data changes; stationary case previously raised before a transition.')
        migrated=copy.deepcopy(original)
        migrated.update(versions=versions,migration=audit,
            hashes={name:digest(temp/name) for name in original['hashes']})
        (temp/'manifest.json').write_text(json.dumps(migrated,indent=2,sort_keys=True)+'\n')
        # Verify source did not change during the copy.
        for name,expected in original['hashes'].items():
            if digest(source/name)!=expected:raise ValueError('source changed during migration')
        temp.rename(target)
    except BaseException:
        shutil.rmtree(temp)
        raise
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','configuration','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    from scripts.training.train_sac_five_behavior import resolve_checkpoint
    from autonav.training.sac.five_behavior_runner import prepare
    _,_,versions,_=prepare(a.configuration,a.manifest)
    source=resolve_checkpoint(a.checkpoint)
    migrate(source,a.output,versions)
    print('MIGRATED_WITH_PROVENANCE:',a.output.resolve())
    print('No training was started. Model, optimizer, replay arrays, counters and RNG preserved.')


if __name__=='__main__':main()
