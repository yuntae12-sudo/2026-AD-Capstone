"""Decision-time GAE with actual physics discounts and episode boundaries."""
import numpy as np


def discounted_tick_rewards(rewards, gamma=0.99):
    rewards = np.asarray(rewards, np.float64)
    if rewards.ndim != 1 or not len(rewards) or not np.isfinite(rewards).all():
        raise ValueError("nonempty finite tick rewards required")
    return float(np.dot(gamma ** np.arange(len(rewards)), rewards)), float(gamma ** len(rewards))


def decision_gae(rewards, values, next_values, discounts, bootstrap, episode_ends,
                 gae_lambda=0.95):
    arrays = [np.asarray(x, np.float64) for x in
              (rewards, values, next_values, discounts, bootstrap, episode_ends)]
    r, v, nv, d, boot, ends = arrays
    if (r.ndim != 1 or not len(r) or any(a.shape != r.shape for a in arrays)
            or any(not np.isfinite(a).all() for a in arrays)
            or np.any((d < 0) | (d > 1))
            or not np.isin(boot, [0, 1]).all() or not np.isin(ends, [0, 1]).all()
            or not 0 <= gae_lambda <= 1):
        raise ValueError("invalid decision-time GAE inputs")
    advantage = np.empty_like(r)
    carry = 0.0
    for i in range(len(r) - 1, -1, -1):
        delta = r[i] + d[i] * boot[i] * nv[i] - v[i]
        carry = delta + d[i] * gae_lambda * (1 - ends[i]) * carry
        advantage[i] = carry
    return advantage, advantage + v
