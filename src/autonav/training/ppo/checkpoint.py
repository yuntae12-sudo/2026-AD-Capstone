"""PPO-only checkpoints; the frozen SAC is identified, never serialized anew."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from flax import serialization

from autonav.decision.ppo.policy import SAC_CHECKPOINT_FORMAT, ACTION_ORDER, BINDING


def save(directory, state, key, metadata):
    directory=Path(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    sac_hash=metadata['frozen_sac_learner_sha256']
    if len(sac_hash)!=64 or any(c not in '0123456789abcdef' for c in sac_hash):
        raise ValueError('invalid frozen SAC fingerprint')
    raw=serialization.to_bytes(dict(state=state,key=key))
    state_hash=hashlib.sha256(raw).hexdigest()
    meta=dict(metadata,checkpoint_format=SAC_CHECKPOINT_FORMAT,state_sha256=state_hash,
        exact_resume_supported=False,
        run=dict(action_order=list(ACTION_ORDER),runtime=dict(contract_schema=3,binding=BINDING,
            execution='frozen_sac_command_fan_pd')))
    meta_raw=(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    specification=dict(model_id=directory.name,state_sha256=state_hash,
        metadata_sha256=hashlib.sha256(meta_raw).hexdigest(),frozen_sac_learner_sha256=sac_hash)
    with TemporaryDirectory(prefix='.checkpoint-',dir=directory.parent) as temporary:
        staged=Path(temporary)/'payload';staged.mkdir()
        (staged/'state.msgpack').write_bytes(raw)
        (staged/'metadata.json').write_bytes(meta_raw)
        (staged/'model_identity.json').write_text(json.dumps(specification,indent=2)+'\n')
        staged.rename(directory)
    return directory


def restore_state(directory, template_state, template_key, expected_sac_sha256):
    """Restore optimizer/RNG for verification or explicit new-episode continuation.

    This does not restore an in-flight environment or claim exact run resume.
    """
    from autonav.decision.ppo.policy import _read_parameters, read_specification
    directory=Path(directory)
    spec=read_specification(directory/'model_identity.json')
    if spec.get('frozen_sac_learner_sha256') != expected_sac_sha256:
        raise ValueError('frozen SAC differs from training checkpoint')
    _read_parameters(directory,spec)
    restored=serialization.from_bytes(dict(state=template_state,key=template_key),
                                     (directory/'state.msgpack').read_bytes())
    return restored['state'],restored['key']
