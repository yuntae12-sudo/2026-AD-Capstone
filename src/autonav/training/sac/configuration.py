"""Resolve and validate five-behavior SAC configuration files."""

from autonav.io import read_json
from autonav.paths import repository_root

ROOT = repository_root()


def load_configuration(path):
    c = read_json(path)
    environment_settings = read_json(ROOT / c['environment_configuration'])
    traffic=environment_settings.get('experimental_traffic',{})
    if traffic:
        from autonav.environment.five_behavior.reactive_rear import validate_trial
        validate_trial(traffic)
        if traffic['status']=='USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT':
            if c.get('traffic_protocol')!=traffic['model']:
                raise ValueError('separate learning requires matching explicit traffic protocol')
        elif c.get('training_permitted') is not False:
            raise ValueError('reactive traffic is diagnostic only; training must remain disabled')
    elif c.get('traffic_protocol'):
        raise ValueError('traffic protocol does not match log replay environment')
    from autonav.training.sac.five_behavior_initialization import FRESH, TRANSFER
    if (c['version'] != 'five_behavior_joint_v1'
            or c['initialization'] not in (FRESH, TRANSFER)
            or c['batch_size'] != 256 or c['warmup_transitions'] < 5000):
        raise ValueError('unsupported joint SAC protocol')
    for key in ('seed', 'warmup_transitions', 'minimum_replay_per_mode', 'batch_size',
                'replay_capacity', 'online_updates', 'checkpoint_every_episodes',
                'evaluation_every_updates', 'evaluation_scenes_per_mode',
                'maximum_episodes', 'maximum_episodes_without_update'):
        if type(c[key]) is not int or c[key] < (0 if key == 'seed' else 1):
            raise ValueError('invalid integer setting: ' + key)
    if c['replay_capacity'] < max(c['warmup_transitions'], 5*c['minimum_replay_per_mode']):
        raise ValueError('replay capacity is below warmup/mode minimum')
    recipe = read_json(ROOT / c['selector_configuration'])
    from autonav.planning.fan.configuration import command_selector as HybridFanSelector
    HybridFanSelector(recipe)
    if (recipe['total_candidates'] != 7 or recipe['road_margin_m'] != .1
            or recipe['collision_margin_m'] != .3 or recipe['reward_ttc_threshold_s'] != 3):
        raise ValueError('joint runner preserves seven candidates and safety/reward settings')
    return c
