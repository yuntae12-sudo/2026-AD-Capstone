"""Content hashes and the implementation files covered by SAC provenance."""

from pathlib import Path
import hashlib

SAC_SOURCE_ROOTS = (
    'src/autonav/paths.py', 'src/autonav/io.py', 'src/autonav/provenance.py',
    'src/autonav/contracts', 'src/autonav/scenarios',
    'src/autonav/environment/womd_control', 'src/autonav/environment/five_behavior',
    'src/autonav/planning', 'src/autonav/control', 'src/autonav/safety',
    'src/autonav/training/sac', 'src/autonav/evaluation/sac',
)


def sac_source_paths(root):
    """All implementation files behind SAC execution after responsibility splits.

    Hash the real new bytes and paths. This never translates a historical hash
    or makes an old checkpoint pass a current-source comparison.
    """
    paths = set()
    for name in SAC_SOURCE_ROOTS:
        path = Path(root) / name
        if path.is_dir():
            paths.update(path.rglob('*.py'))
        elif path.is_file():
            paths.add(path)
        else:
            raise FileNotFoundError(path)
    return sorted(paths)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def selection_source_hashes(root, entrypoint):
    ROOT = Path(root)
    paths = [Path(entrypoint), ROOT/'src/autonav/scenarios/five_behavior_selection.py',
             ROOT/'src/autonav/scenarios/womd20.py', ROOT/'configs/environment/five_behavior_base.json']
    paths.extend(sac_source_paths(ROOT))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}
