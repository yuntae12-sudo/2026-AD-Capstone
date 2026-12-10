"""Atomic episode-boundary checkpoints, including replay and RNG states."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from flax import serialization
from autonav.training.sac.replay import Replay


def save_checkpoint(path, state, replay, versions, run_state, *, episode_boundary):
    if not episode_boundary:
        raise ValueError("checkpoint allowed only at an episode boundary")
    if replay.versions != versions:
        raise ValueError("replay/learner version mismatch")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=path.name + "-", dir=path.parent))
    try:
        (temporary / "learner.msgpack").write_bytes(serialization.to_bytes(state))
        replay.save(temporary / "replay.npz")
        manifest = dict(
            versions=versions,
            episode_boundary=True,
            run_state=run_state,
            hashes={
                name: file_hash(temporary / name)
                for name in ("learner.msgpack", "replay.npz")
            },
        )
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temporary.rename(path)
    except BaseException:
        shutil.rmtree(temporary)
        raise


def load_checkpoint(path, template, versions, *, replay_type=Replay):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["versions"] != versions or not manifest["episode_boundary"]:
        raise ValueError("incompatible checkpoint")
    for name, expected in manifest["hashes"].items():
        if (
            name not in ("learner.msgpack", "replay.npz")
            or file_hash(path / name) != expected
        ):
            raise ValueError("checkpoint checksum mismatch")
    state = serialization.from_bytes(template, (path / "learner.msgpack").read_bytes())
    return state, replay_type.load(path / "replay.npz", versions), manifest["run_state"]

from autonav.provenance import file_hash


def resolve_checkpoint(path):
    if path is None:
        raise ValueError('--checkpoint is required')
    path = Path(path).resolve()
    if path.is_file():
        pointer = json.loads(path.read_text())
        target = Path(pointer['path'])
        from autonav.provenance import file_hash
        if file_hash(target/'manifest.json') != pointer['manifest_sha256']:
            raise ValueError('checkpoint pointer checksum mismatch')
        path = target
    if not (path/'manifest.json').is_file():
        raise ValueError('checkpoint manifest missing')
    return path
