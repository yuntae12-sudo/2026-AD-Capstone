"""Inspect experiment artifacts and restore recorded sources; never train."""
import argparse
import json
from pathlib import Path
from autonav.paths import repository_root
from autonav.catalog import (load_catalog, load_history, select_records, current_inventory,
    verify, verify_history, restore_history)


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
