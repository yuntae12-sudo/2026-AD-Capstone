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


def load_history(root):
    """History is source recovery metadata, never a model compatibility claim."""
    data = json.loads((Path(root) / 'experiments/historical.json').read_text())
    if data.get('schema_version') != 1:
        raise ValueError('unsupported source history schema')
    ids = [r['id'] for r in data['records']]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate source history id')
    for record in data['records']:
        commit = record['source_commit']
        if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError('expected full source commit SHA')
        for item in record['files']:
            contained(root, item['path'])
            contained(root, item['git_path'])
        contained(root, record['snapshot']['path'])
    return data


def current_inventory(root, catalog, all_entries=False):
    inventory = json.loads((Path(root) / 'experiments/inventory.json').read_text())
    if all_entries:
        return inventory
    by_path = {c['path']: c for c in inventory['configurations']}
    selected = {a['path'] for r in catalog['records'] if r['classification'] == 'CURRENT_HANDOFF'
                for a in r['artifacts'] if a['path'] in by_path}
    pending = list(selected)
    while pending:
        for child in by_path[pending.pop()].get('configuration_references', []):
            if child not in by_path:
                raise ValueError(f'current configuration dependency missing: {child}')
            if child not in selected:
                selected.add(child)
                pending.append(child)
    return dict(inventory, scope='CURRENT_HANDOFF_CONFIG_CLOSURE_AND_COMMON_ENTRYPOINTS',
                configurations=[c for c in inventory['configurations'] if c['path'] in selected],
                scripts=[s for s in inventory['scripts'] if s['classification'] == 'COMMON_ENTRYPOINT'],
                all_entries_command='python -m scripts catalog inventory --all',
                history_command='python -m scripts catalog history',
                performance_qualified=False)


def verify_history(root, records, require_local=False):
    import subprocess
    rows = []
    for record in records:
        for item in record['files']:
            result = subprocess.run(['git', '-C', str(root), 'show',
                                     record['source_commit'] + ':' + item['git_path']],
                                    capture_output=True)
            state = ('MISSING' if result.returncode else 'MATCH' if
                     hashlib.sha256(result.stdout).hexdigest() == item['git_sha256'] else 'MISMATCH')
            rows.append(dict(id=record['id'], path=item['git_path'], storage='git', status=state))
        snapshot = record['snapshot']
        path = contained(root, snapshot['path'])
        state = ('LOCAL_MISSING' if not path.is_file() else 'MATCH' if
                 hashlib.sha256(path.read_bytes()).hexdigest() == snapshot['sha256'] else 'MISMATCH')
        rows.append(dict(id=record['id'], path=snapshot['path'], storage='local', status=state))
    failed = any(r['status'] in ('MISSING', 'MISMATCH') or
                 (require_local and r['status'] == 'LOCAL_MISSING') for r in rows)
    return dict(status='FAILED' if failed else 'SOURCE_BYTES_VERIFIED', artifacts=rows,
                local_missing=sum(r['status'] == 'LOCAL_MISSING' for r in rows),
                scope='SOURCE_ONLY_NOT_ORIGINAL_MODEL_RUNTIME_OR_PERFORMANCE')


def restore_history(root, record, output, snapshot=False):
    """Extract checked source to a new directory; never install or execute it."""
    import io
    import shutil
    import subprocess
    import tarfile
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if snapshot:
        artifact = record['snapshot']
        payload = contained(root, artifact['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != artifact['sha256']:
            raise ValueError('working source snapshot checksum mismatch')
    else:
        payload = subprocess.check_output(['git', '-C', str(root), 'archive',
                                           '--format=tar', record['source_commit']])
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:*') as archive:
        members = archive.getmembers()
        names = set()
        for member in members:
            contained(output, member.name)
            if not (member.isfile() or member.isdir()) or member.name in names:
                raise ValueError('source archive contains a link, special file or duplicate path')
            names.add(member.name)
        by_name = {m.name: m for m in members if m.isfile()}
        for item in record['files']:
            name = item['path'] if snapshot else item['git_path']
            digest = item['sha256'] if snapshot else item['git_sha256']
            member = by_name.get(name)
            if member is None or hashlib.sha256(archive.extractfile(member).read()).hexdigest() != digest:
                raise ValueError(f'restored source checksum mismatch: {name}')
        # All archive members and selected source hashes pass before output exists.
        output.mkdir(parents=True, exist_ok=False)
        try:
            for member in members:
                path = contained(output, member.name)
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('xb') as target, archive.extractfile(member) as source:
                        shutil.copyfileobj(source, target)
                    path.chmod(member.mode & 0o777)
        except BaseException:
            shutil.rmtree(output)
            raise
    return dict(status='SOURCE_RESTORED', id=record['id'], output=str(output),
                source_commit=record['source_commit'],
                layout='pre_retirement_worktree' if snapshot else 'committed_source',
                files=len(by_name), executed=False, model_compatibility_verified=False,
                note='Development source recovery only. Use the experiment frozen source for old checkpoints.')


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
        history = Path(root) / 'experiments/historical.json'
        records = load_history(root)['records'] if history.is_file() else []
        retired = sum(sum(f['path'].startswith('scripts/') for f in r['files'])
                      for r in records if r['classification'] != 'RETIRED_COMPATIBILITY_SOURCE')
        compatibility = sum(len(r['files']) for r in records if r['classification'] == 'RETIRED_COMPATIBILITY_SOURCE')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(status='UNAVAILABLE', error=str(exc))
    return dict(status='AVAILABLE', records=len(data['records']), retired_scripts=retired,
                retired_compatibility_files=compatibility,
                current=[dict(id=r['id'], label=r['label']) for r in data['records']
                         if r['classification'] == 'CURRENT_HANDOFF'],
                command='python -m scripts catalog inventory',
                history_command='python -m scripts catalog history', verified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('list', 'show', 'verify', 'inventory', 'history', 'verify-history', 'restore'))
    parser.add_argument('id', nargs='?')
    parser.add_argument('--require-local', action='store_true', help='로컬 모델·결과 누락도 실패로 표시')
    parser.add_argument('--all', action='store_true', help='inventory에서 과거·공용 설정까지 모두 표시')
    parser.add_argument('--output', type=Path, help='restore의 새 소스 복원 폴더; 실행하지 않음')
    parser.add_argument('--snapshot', action='store_true', help='Git 대신 로컬의 정리 직전 작업 소스 복원')
    args = parser.parse_args(argv)
    if args.all and args.command != 'inventory':
        parser.error('--all is only valid for inventory')
    if (args.output is not None or args.snapshot) and args.command != 'restore':
        parser.error('--output and --snapshot are only valid for restore')
    root = repository_root()
    try:
        if args.command in ('history', 'verify-history', 'restore'):
            records = select_records(load_history(root), args.id)
            if args.command == 'restore':
                if args.id is None or args.output is None:
                    parser.error('restore requires an id and --output <new-directory>')
                result = restore_history(root, records[0], args.output, args.snapshot)
            elif args.command == 'verify-history':
                result = verify_history(root, records, args.require_local)
            else:
                result = records
        elif args.command == 'show':
            if args.id is None:
                parser.error('show requires an experiment id')
            result = select_records(load_catalog(root), args.id)[0]
        elif args.command == 'verify':
            result = verify(root, select_records(load_catalog(root), args.id), args.require_local)
        elif args.command == 'inventory':
            if args.id:
                parser.error('inventory does not take an experiment id')
            result = current_inventory(root, load_catalog(root), args.all)
        else:
            records = select_records(load_catalog(root), args.id)
            result = [{k: r[k] for k in ('id', 'label', 'classification', 'scope')} for r in records]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command in ('verify', 'verify-history') and result['status'] == 'FAILED':
            return 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
