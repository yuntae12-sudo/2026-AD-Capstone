"""Saved-rollout pairing rules, independent of simulator and policy imports."""


def require_paired(episodes):
    if len(episodes) != 2:
        raise ValueError('comparison requires exactly two episodes')
    require_comparable(episodes)


def require_comparable(episodes):
    if len(episodes) not in (2, 3):
        raise ValueError('comparison requires two or three episodes')
    a = episodes[0]
    for b in episodes[1:]:
        if (a['scene_id'], a['provider'], a['seed']) != (b['scene_id'], b['provider'], b['seed']):
            raise ValueError('comparison scene/provider/seed mismatch')
        if a['frames'][0] != b['frames'][0] or a['map'] != b['map']:
            raise ValueError('comparison initial states/map mismatch')
    for episode in episodes:
        if [f['tick'] for f in episode['frames']] != list(range(len(episode['frames']))):
            raise ValueError('noncontiguous visualization ticks')


def frame_at(episode, tick):
    """Hold a finished episode visibly; never invent subsequent motion."""
    index = min(tick, len(episode['frames']) - 1)
    return episode['frames'][index], tick > index
