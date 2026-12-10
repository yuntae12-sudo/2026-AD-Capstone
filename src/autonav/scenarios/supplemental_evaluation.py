"""Explicit approved evaluation-only additions; frozen hash splits stay intact."""
from autonav.paths import repository_root
import hashlib
import json
from pathlib import Path

REGISTRY=repository_root()/'data/manifests/supplemental_evaluation_registry.json'
VERSION='split_v2_with_official_eval_v1'


def policy():
    raw=REGISTRY.read_bytes();data=json.loads(raw)
    if data['status']!='USER_APPROVED_DEVELOPMENT_EVALUATION_ONLY':
        raise ValueError('supplemental evaluation requires an approved registry')
    return data,hashlib.sha256(raw).hexdigest()


def validate_split(row,manifest,expected,bucket):
    registry,sha=policy()
    items={x['scene_id']:x for x in registry['scenes']}
    item=items.get(row['scene_id'])
    if row['group_id'] in {x['group_id'] for x in registry['scenes']} and item is None:
        raise ValueError('supplemental evaluation group cannot enter another split')
    if item is None:
        if row['split']!=expected or row['bucket']!=bucket:
            raise ValueError('scene split/hash mismatch')
        return
    if (manifest['split_version']!=VERSION or manifest.get('supplemental_registry_sha256')!=sha
            or row['split']!='validation' or row.get('evaluation_only') is not True
            or row.get('original_hash_split')!=expected or row['bucket']!=bucket
            or row.get('source_split')!='official_validation'
            or row.get('evaluation_scope')!='SUPPLEMENTAL_DEVELOPMENT_NOT_INDEPENDENT_TEST'):
        raise ValueError('registered evaluation-only scene cannot enter training or an unapproved split')
    for key in ('raw_sha256','group_id','source_shard','record_index'):
        if row[key]!=item[key]:raise ValueError('supplemental evaluation provenance mismatch: '+key)
    if [row['start_frame'],row['mode']] not in item['conditions']:
        raise ValueError('unregistered supplemental evaluation condition')
