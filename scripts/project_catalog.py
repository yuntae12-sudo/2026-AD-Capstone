"""Read-only experiment index; file integrity is not execution compatibility."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from autonav.paths import repository_root


def contained(root, name):
    part = PurePosixPath(name)
    if part.is_absolute() or '..' in part.parts or not part.parts:
        raise ValueError(f'expected repository-relative path: {name}')
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'path escapes repository: {name}')
    return path


def load_catalog(root):
    data = json.loads((Path(root) / 'experiments/catalog.json').read_text())
    if data.get('schema_version') != 1:
        raise ValueError('unsupported experiment catalog schema')
    ids = [record['id'] for record in data['records']]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate experiment id')
    for record in data['records']:
        for artifact in record['artifacts']:
            contained(root, artifact['path'])
            if artifact['storage'] not in ('repository', 'local'):
                raise ValueError('unknown artifact storage')
            digest = artifact['sha256']
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('invalid artifact sha256')
    return data


def select_records(data, record_id=None):
    records = data['records']
    if record_id is None:
        return records
    selected = [r for r in records if r['id'] == record_id]
    if not selected:
        raise ValueError(f'unknown experiment id: {record_id}')
    return selected


def verify(root, records, require_local=False):
    """Compare recorded bytes; never load a model, update a hash or start a run."""
    rows = []
    for record in records:
        for artifact in record['artifacts']:
            path = contained(root, artifact['path'])
            if not path.is_file():
                state = 'LOCAL_MISSING' if artifact['storage'] == 'local' else 'MISSING'
            else:
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                state = 'MATCH' if digest.hexdigest() == artifact['sha256'] else 'MISMATCH'
            rows.append(dict(experiment=record['id'], path=artifact['path'], status=state))
    failed = any(r['status'] in ('MISSING', 'MISMATCH')
                 or (require_local and r['status'] == 'LOCAL_MISSING') for r in rows)
    return dict(status='FAILED' if failed else 'FILES_VERIFIED', artifacts=rows,
                local_missing=sum(r['status'] == 'LOCAL_MISSING' for r in rows),
                scope='FILE_INTEGRITY_ONLY_NOT_RUNTIME_COMPATIBILITY_OR_PERFORMANCE')


def summary(root):
    """Small dashboard view; avoids hashing model files on each refresh."""
    try:
        data = load_catalog(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(status='UNAVAILABLE', error=str(exc))
    return dict(status='AVAILABLE', records=len(data['records']),
                current=[dict(id=r['id'], label=r['label']) for r in data['records']
                         if r['classification'] == 'CURRENT_HANDOFF'],
                command='python -m scripts catalog list', verified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('list', 'show', 'verify', 'inventory'))
    parser.add_argument('id', nargs='?')
    parser.add_argument('--require-local', action='store_true', help='로컬 모델·결과 누락도 실패로 표시')
    args = parser.parse_args(argv)
    root = repository_root()
    try:
        data = load_catalog(root)
        records = select_records(data, args.id)
        if args.command == 'show':
            if args.id is None:
                parser.error('show requires an experiment id')
            result = records[0]
        elif args.command == 'verify':
            result = verify(root, records, args.require_local)
        elif args.command == 'inventory':
            if args.id:
                parser.error('inventory does not take an experiment id')
            result = json.loads((root / 'experiments/inventory.json').read_text())
        else:
            result = [{k: r[k] for k in ('id', 'label', 'classification', 'scope')} for r in records]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == 'verify' and result['status'] == 'FAILED':
            return 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
