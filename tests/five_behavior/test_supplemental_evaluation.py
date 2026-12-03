import pytest
from autonav.training.sac.supplemental_evaluation import policy, validate_split, VERSION


def row():
    registry,sha=policy();r=dict(registry['scenes'][0]);r.pop('conditions')
    r.update(start_frame=10,mode='MERGE',split='validation',bucket=26,evaluation_only=True,
        original_hash_split='train',source_split='official_validation',
        evaluation_scope='SUPPLEMENTAL_DEVELOPMENT_NOT_INDEPENDENT_TEST')
    return r,dict(split_version=VERSION,supplemental_registry_sha256=sha)


def test_explicit_eval_only_registration_and_training_exclusion():
    r,m=row();validate_split(r,m,'train',26)
    r['split']='train'
    with pytest.raises(ValueError,match='evaluation-only'):validate_split(r,m,'train',26)


@pytest.mark.parametrize('key,value',[('raw_sha256','wrong'),('source_split','train'),
    ('source_shard','wrong'),('record_index',187),('evaluation_only',False),
    ('mode','STOP'),('start_frame',11),('bucket',27)])
def test_provenance_and_condition_cannot_be_silently_relabelled(key,value):
    r,m=row();r[key]=value
    with pytest.raises(ValueError):validate_split(r,m,'train',26)


def test_frozen_splits_remain_strict_and_registry_is_version_bound():
    r,m=row();m['supplemental_registry_sha256']='wrong'
    with pytest.raises(ValueError):validate_split(r,m,'train',26)
    r={'scene_id':'other','group_id':'other','split':'train','bucket':8}
    validate_split(r,{'split_version':'split_v2'},'train',8)
    r['split']='validation'
    with pytest.raises(ValueError,match='split/hash'):validate_split(r,{'split_version':'split_v2'},'train',8)
