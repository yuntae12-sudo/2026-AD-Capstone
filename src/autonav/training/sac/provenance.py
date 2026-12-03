"""Record SAC experiment versions and traffic semantics."""

from autonav.io import read_json
from autonav.paths import repository_root
from autonav.provenance import file_hash
import importlib.metadata
import platform

ROOT = repository_root()


def traffic_semantics(config):
    traffic=dict(read_json(ROOT/config['environment_configuration']).get(
        'experimental_traffic', {'model':'log_replay'}))
    if traffic['model']!='log_replay':
        traffic['actor_validity_semantics']='propagate_idm_route_end_v1'
    return traffic


def experiment_versions(manifest, configuration, config):
    from autonav.training.sac.five_behavior_initialization import initialization_metadata, TRANSFER
    initialization = initialization_metadata(config)
    from autonav.provenance import sac_source_paths
    paths = set(sac_source_paths(ROOT))
    paths.update(ROOT/p for p in ('src/autonav/scenarios/womd20.py',
        'src/autonav/scenarios/five_behavior_selection.py', 'scripts/training/train_sac_five_behavior.py',
        'configs/contracts/planning_v3.json', 'requirements.txt', 'requirements-five-behavior.txt'))
    from autonav.scenarios.supplemental_evaluation import REGISTRY
    paths.add(REGISTRY)
    paths.update((ROOT/'src/autonav/scenarios/vendor/waymo_open_dataset/protos').rglob('*.py'))
    sources = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}
    from autonav.training.sac.five_behavior import REPLAY_SEMANTICS
    from autonav.training.sac.hybrid_collection import ACTION_SEMANTICS
    return dict(runner='five_behavior_joint_v1', initialization=initialization, observation_semantics=REPLAY_SEMANTICS,
                traffic_semantics=traffic_semantics(config),
                action_semantics=ACTION_SEMANTICS, source_sha256=sources,
                manifest_sha256=file_hash(manifest), configuration_sha256=file_hash(configuration),
                environment_sha256=file_hash(ROOT/config['environment_configuration']),
                selector_sha256=file_hash(ROOT/config['selector_configuration']),
                python=platform.python_version(),
                dependencies={name: importlib.metadata.version(name) for name in
                              ('jax', 'jaxlib', 'flax', 'optax', 'numpy', 'shapely', 'tensorflow', 'waymo-waymax')})
