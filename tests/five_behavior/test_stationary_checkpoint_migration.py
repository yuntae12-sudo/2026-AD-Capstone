import copy
import json
import numpy as np
import pytest
from scripts.diagnostics.migrate_sac_stationary_rear_checkpoint import PATCHES, digest, migrate, validate_delta


def versions():
    old=dict(source_sha256={p:v[0] for p,v in PATCHES.items()},configuration_sha256='fixed',
             observation_semantics='unchanged',dependencies={'numpy':'fixed'})
    new=copy.deepcopy(old)
    new['source_sha256']={p:v[1] for p,v in PATCHES.items()}
    return old,new


def test_copy_preserves_original_payload_counters_rng_and_provenance(tmp_path):
    old,new=versions();source=tmp_path/'old';source.mkdir()
    (source/'learner.msgpack').write_bytes(b'model-and-optimizer-bytes')
    meta=dict(versions=old,size=3,cursor=3,rng={'state':123})
    data=np.arange(18,dtype=np.float64).reshape(3,6)
    np.savez(source/'replay.npz',metadata=np.array(json.dumps(meta)),raw_u=data)
    hashes={n:digest(source/n) for n in ('learner.msgpack','replay.npz')}
    original=dict(versions=old,episode_boundary=True,hashes=hashes,
                  run_state={'progress':{'updates':505},'scene_rng':{'state':9}})
    (source/'manifest.json').write_text(json.dumps(original))
    old_manifest=digest(source/'manifest.json');target=tmp_path/'new'
    migrate(source,target,new)
    assert digest(source/'manifest.json')==old_manifest
    assert all(digest(source/n)==h for n,h in hashes.items())
    assert digest(target/'learner.msgpack')==hashes['learner.msgpack']
    result=json.loads((target/'manifest.json').read_text())
    assert result['run_state']==original['run_state'] and result['versions']==new
    assert result['migration']['source_versions']==old
    with np.load(target/'replay.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['raw_u'],data)
        saved=json.loads(str(a['metadata']));assert saved==dict(meta,versions=new)
    with pytest.raises(FileExistsError):migrate(source,target,new)


@pytest.mark.parametrize('change',['config','reward','dependency','unknown-source','unpinned-fix'])
def test_unrelated_or_unreviewed_changes_cannot_migrate(change):
    old,new=versions()
    if change=='config':new['configuration_sha256']='changed'
    if change=='reward':new['source_sha256']['reward.py']='changed'
    if change=='dependency':new['dependencies']['numpy']='changed'
    if change=='unknown-source':old['source_sha256'][next(iter(PATCHES))]='changed'
    if change=='unpinned-fix':new['source_sha256'][next(iter(PATCHES))]='changed'
    with pytest.raises(ValueError):validate_delta(old,new)
