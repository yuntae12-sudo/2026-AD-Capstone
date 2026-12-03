#!/usr/bin/env python3
"""Restore a Git source snapshot and run an old entrypoint without changing hashes.

This does not migrate checkpoints or relabel old results as current-code results.
Data and outputs remain in the caller's project; source/configs come from Git.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

from autonav.paths import repository_root

BASELINE = "7bdb0cbb7926d5868f246b4369dcecbc25acf589"
HASHED_FLAT_DIRECTORIES = (
    'src/contracts', 'src/environment/womd_control',
    'src/environment/five_behavior', 'src/planning', 'src/training/sac',
    'src/scenarios/vendor/waymo_open_dataset/protos',
)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def source_tree(root, revision):
    commit = git(root, "rev-parse", "--verify", revision + "^{commit}").decode().strip()
    entries = {}
    for item in git(root, "ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
        if not item:
            continue
        header, path = item.split(b"\t", 1)
        mode, kind, digest = header.decode().split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError("unsupported source entry: " + path.decode())
        entries[path.decode()] = digest
    return commit, entries


def verify_source(snapshot, entries):
    for name, expected in entries.items():
        # Only placeholder files live below outputs in the baseline. The actual
        # output link intentionally belongs to the current project.
        if name.startswith("outputs/"):
            continue
        path = snapshot / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing original source: " + name)
        data = path.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if digest != expected:
            raise ValueError("original source changed: " + name)


def prepare_git_metadata(snapshot, root, commit):
    """Keep old provenance calls bound to the historical commit, not current HEAD."""
    if not (snapshot / '.git').exists():
        subprocess.run(['git', 'init', '-q', str(snapshot)], check=True)
        objects = git(root, 'rev-parse', '--path-format=absolute', '--git-path', 'objects').decode().strip()
        (snapshot / '.git/objects/info/alternates').write_text(objects + '\n')
        git(snapshot, 'update-ref', '--no-deref', 'HEAD', commit)
        git(snapshot, 'read-tree', commit)
    if git(snapshot, 'rev-parse', 'HEAD').decode().strip() != commit:
        raise ValueError('snapshot Git HEAD changed')


def link_local_data(snapshot, root):
    """Expose local datasets/locators while preserving tracked frozen manifests."""
    def link(source, target):
        if not target.exists() and not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=source.is_dir())
        elif source.is_dir() and target.is_dir() and not target.is_symlink():
            for child in source.iterdir():
                link(child, target / child.name)
    if (root / 'data').is_dir():
        link(root / 'data', snapshot / 'data')


def prepare(root, revision=BASELINE):
    root = Path(root).resolve()
    commit, entries = source_tree(root, revision)
    cache = root / "outputs/compatibility"
    cache.mkdir(parents=True, exist_ok=True)
    snapshot = cache / commit
    if not snapshot.exists():
        archive = git(root, "archive", "--format=tar", commit)
        with tempfile.TemporaryDirectory(prefix="source-", dir=cache) as temporary:
            staging = Path(temporary) / "runtime"
            staging.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
                for member in stream.getmembers():
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                        raise ValueError("unsafe Git archive member")
                    if path.parts[0] == "outputs":
                        continue
                    stream.extract(member, staging)
            (staging / "outputs").symlink_to(root / "outputs", target_is_directory=True)
            # Keep frozen tracked manifests from Git. Only raw WOMD is linked.
            if (root / "data/womd").exists():
                (staging / "data/womd").symlink_to(root / "data/womd", target_is_directory=True)
            verify_source(staging, entries)
            staging.rename(snapshot)
    if (snapshot / "outputs").resolve() != root / "outputs":
        raise ValueError("snapshot outputs link does not match this project")
    verify_source(snapshot, entries)
    prepare_git_metadata(snapshot, root, commit)
    link_local_data(snapshot, root)
    return snapshot, commit


def prepare_checkpoint(root, checkpoint, source_files=None, revision=BASELINE):
    """Reconstruct recorded bytes in a NEW tree; the original loader stays strict.

    A Git commit can postdate an uncommitted experiment. Missing/different files
    must come from an explicitly supplied archive and match the checkpoint SHA.
    This is source reconstruction, not checkpoint migration.
    """
    root = Path(root).resolve()
    checkpoint = (root / checkpoint).resolve()
    if checkpoint.is_file():
        pointer = json.loads(checkpoint.read_text())
        checkpoint = (root / pointer['path']).resolve()
        if hashlib.sha256((checkpoint/'manifest.json').read_bytes()).hexdigest() != pointer['manifest_sha256']:
            raise ValueError('checkpoint pointer checksum mismatch')
    metadata = (checkpoint/'manifest.json').read_bytes()
    meta = json.loads(metadata)
    if meta.get('versions', {}).get('runner') != 'five_behavior_joint_v1':
        raise ValueError('source reconstruction supports five_behavior_joint_v1 only')
    expected = meta['versions']['source_sha256']
    if not expected:
        raise ValueError('checkpoint source map is empty')
    original, commit = prepare(root, revision)
    snapshot = original.parent / ('checkpoint-' + hashlib.sha256(metadata).hexdigest())
    source_files = (root / source_files).resolve() if source_files else None
    for name in expected:
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or p.parts[0] not in ('src', 'scripts', 'configs', 'requirements.txt', 'requirements-five-behavior.txt'):
            raise ValueError('unsupported checkpoint source path')
    if not snapshot.exists():
        with tempfile.TemporaryDirectory(prefix='checkpoint-source-', dir=original.parent) as temporary:
            staging = Path(temporary)/'runtime'
            shutil.copytree(original, staging, symlinks=True,
                            ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
            replacements = []
            for name, digest in expected.items():
                target = staging/name
                if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
                    continue
                candidate = source_files/name if source_files else None
                if candidate is None or not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
                    raise ValueError('exact archived source required: ' + name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(candidate.read_bytes())
                replacements.append(name)
            removed = []
            # Original experiment_versions uses these flat globs. Files added
            # AFTER training must not enter that historical source fingerprint.
            for folder in HASHED_FLAT_DIRECTORIES:
                for path in (staging/folder).glob('*.py'):
                    name = str(path.relative_to(staging))
                    if name not in expected:
                        path.unlink()
                        removed.append(name)
            (staging/'source-reconstruction.json').write_text(json.dumps(dict(
                baseline_commit=commit, checkpoint_manifest_sha256=hashlib.sha256(metadata).hexdigest(),
                replaced_with_recorded_bytes=replacements, excluded_post_training_files=removed,
                checkpoint_modified=False), indent=2)+'\n')
            staging.rename(snapshot)
    # Verify every byte, including unmodified supporting files, on reuse too.
    if (snapshot / 'outputs').resolve() != root / 'outputs':
        raise ValueError('snapshot outputs link does not match this project')
    for folder in HASHED_FLAT_DIRECTORIES:
        actual = {str(p.relative_to(snapshot)) for p in (snapshot/folder).glob('*.py')}
        wanted = {name for name in expected if str(PurePosixPath(name).parent) == folder and name.endswith('.py')}
        if actual != wanted:
            raise ValueError('checkpoint source file set mismatch: ' + folder)
    _, baseline_files = source_tree(root, revision)
    for name, digest in baseline_files.items():
        if name.startswith('outputs/') or name in expected:
            continue
        p = snapshot/name
        if not p.exists() and name.endswith('.py') and str(PurePosixPath(name).parent) in HASHED_FLAT_DIRECTORIES:
            continue
        verify_source(snapshot, {name:digest})
    for name, digest in expected.items():
        p = snapshot/name
        if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError('checkpoint source checksum mismatch: ' + name)
    prepare_git_metadata(snapshot, root, commit)
    link_local_data(snapshot, root)
    return snapshot, commit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ref", default=BASELINE)
    parser.add_argument("--entry", help="original relative scripts/*.py path")
    parser.add_argument("--checkpoint", type=Path, help="reconstruct this checkpoint's exact recorded source")
    parser.add_argument("--source-files", type=Path, help="archive directory containing exact missing source bytes")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    root = repository_root()
    if args.source_files and not args.checkpoint:
        parser.error('--source-files requires --checkpoint')
    snapshot, commit = (prepare_checkpoint(root, args.checkpoint, args.source_files, args.source_ref)
                        if args.checkpoint else prepare(root, args.source_ref))
    if args.prepare_only:
        print(json.dumps(dict(source_commit=commit, source_root=str(snapshot),
                              scope="ORIGINAL_SOURCE_NOT_MIGRATED")))
        return
    entry = PurePosixPath(args.entry or "")
    if not args.entry or entry.is_absolute() or ".." in entry.parts or entry.parts[0] != "scripts" or entry.suffix != ".py":
        parser.error("--entry must be an original relative scripts/*.py path")
    if not (snapshot / entry).is_file():
        parser.error("entry does not exist in the original source")
    tail = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    pythonpath = [str(snapshot)]
    if (snapshot / "src/autonav").is_dir():
        pythonpath.insert(0, str(snapshot / "src"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(pythonpath), AUTONAV_PROJECT_ROOT=str(snapshot))
    print("Original source:", commit, "(checkpoint metadata unchanged)", flush=True)
    raise SystemExit(subprocess.call([sys.executable, str(snapshot / entry), *tail], cwd=snapshot, env=env))


if __name__ == "__main__":
    main()
