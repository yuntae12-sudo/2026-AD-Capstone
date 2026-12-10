"""On-policy clipped PPO updates; old behavior probabilities stay frozen."""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
import numpy as np
import optax

from autonav.decision.ppo.networks import ActorCritic


def masked_log_probs(logits, mask):
    return jax.nn.log_softmax(jnp.where(mask, logits, -1e9), axis=-1)


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float = 3e-4
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_clip: float = 0.5
    target_kl: float = 0.02
    epochs: int = 10
    minibatch: int = 64

    def __post_init__(self):
        positive = (self.learning_rate, self.clip, self.grad_clip, self.target_kl)
        if (any(not np.isfinite(v) or v <= 0 for v in positive)
                or not 0 < self.clip < 1
                or any(not np.isfinite(v) or v < 0 for v in (self.entropy_coef, self.value_coef))
                or any(type(v) is not int or v < 1 for v in (self.epochs, self.minibatch))):
            raise ValueError('invalid PPO hyperparameters')


def create_state(key, example, hp=Hyperparameters()):
    model = ActorCritic()
    params = model.init(key, example)["params"]
    tx = optax.chain(optax.clip_by_global_norm(hp.grad_clip),
                     optax.adam(hp.learning_rate, eps=1e-5))
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def initialize_from_policy(state, parameters, *, reset_value=False):
    """Transfer actor/shared weights with a fresh optimizer; optionally reset value.

    A changed environment starts a new experiment, not an exact continuation.
    The value-only head is independent of action logits in ActorCritic.
    """
    if jax.tree_util.tree_structure(state.params) != jax.tree_util.tree_structure(parameters):
        raise ValueError('PPO initialization parameter structure mismatch')
    for fresh, loaded in zip(jax.tree_util.tree_leaves(state.params),
                             jax.tree_util.tree_leaves(parameters)):
        if fresh.shape != loaded.shape or fresh.dtype != loaded.dtype:
            raise ValueError('PPO initialization parameter shape/dtype mismatch')
    transferred = dict(parameters)
    if reset_value:
        transferred['value'] = state.params['value']
    return state.replace(params=transferred)


def loss(params, apply_fn, batch, hp):
    logits, value = apply_fn({"params": params}, batch["observations"])
    log_probs = masked_log_probs(logits, batch["observations"]["action_mask"])
    logp = jnp.take_along_axis(log_probs, batch["actions"][:, None], -1)[:, 0]
    log_ratio = logp - batch["old_logp"]
    ratio = jnp.exp(log_ratio)
    policy = -jnp.mean(jnp.minimum(
        ratio * batch["advantages"],
        jnp.clip(ratio, 1 - hp.clip, 1 + hp.clip) * batch["advantages"],
    ))
    value_loss = 0.5 * jnp.mean((value - batch["returns"]) ** 2)
    entropy = -jnp.mean(jnp.sum(jnp.where(
        batch["observations"]["action_mask"], jnp.exp(log_probs) * log_probs, 0
    ), axis=-1))
    total = policy + hp.value_coef * value_loss - hp.entropy_coef * entropy
    return total, dict(loss=total, policy_loss=policy, value_loss=value_loss,
                       entropy=entropy, approx_kl=jnp.mean((ratio - 1) - log_ratio),
                       clip_fraction=jnp.mean(jnp.abs(ratio - 1) > hp.clip))


@partial(jax.jit, static_argnames=("hp",))
def update_minibatch(state, batch, hp):
    (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(
        state.params, state.apply_fn, batch, hp
    )
    metrics["gradient_norm"] = optax.global_norm(grads)
    return state.apply_gradients(grads=grads), metrics


def update(state, batch, rng, hp=Hyperparameters()):
    actions = np.asarray(batch["actions"])
    mask = np.asarray(batch["observations"]["action_mask"])
    if (actions.ndim != 1 or not len(actions) or actions.dtype.kind not in 'iu'
            or mask.shape != (len(actions), 5) or mask.dtype.kind != 'b'
            or np.any((actions < 0) | (actions >= 5))
            or not mask[np.arange(len(actions)), actions].all()):
        raise ValueError("invalid/masked rollout actions")
    for name in ('old_logp', 'advantages', 'returns'):
        values = np.asarray(batch[name])
        if values.shape != actions.shape or not np.isfinite(values).all():
            raise ValueError('invalid rollout ' + name)
    if np.any(np.asarray(batch['old_logp']) > 1e-6):
        raise ValueError('positive behavior log probability')
    if any(np.asarray(x).shape[0] != len(actions) or not np.isfinite(x).all()
           for x in jax.tree_util.tree_leaves(batch['observations'])):
        raise ValueError('invalid rollout observation tensors')
    if hp.epochs < 1 or hp.minibatch < 1:
        raise ValueError("positive epochs and minibatch required")
    batch = dict(batch)
    advantages = np.asarray(batch["advantages"], np.float32)
    batch["advantages"] = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
    metrics = []
    stopped = False
    stop_kl = 0.0
    for _ in range(hp.epochs):
        order = rng.permutation(len(actions))
        for start in range(0, len(actions), hp.minibatch):
            indices = order[start:start + hp.minibatch]
            small = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[indices], batch)
            candidate, values = update_minibatch(state, small, hp)
            values = {k: float(v) for k, v in values.items()}
            if not all(np.isfinite(v) for v in values.values()):
                raise FloatingPointError("nonfinite PPO loss/gradient; update rejected")
            if values["approx_kl"] > hp.target_kl:
                stopped = True
                stop_kl = values["approx_kl"]
                break  # Reject this minibatch before applying its gradient.
            state = candidate
            metrics.append(values)
        if stopped:
            break
    if not metrics:
        raise RuntimeError("no PPO minibatch accepted; inspect old-policy consistency/KL")
    result = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    result.update(optimizer_steps=len(metrics), early_stop=stopped,
                  kl_at_stop=stop_kl,
                  max_applied_kl=max(m["approx_kl"] for m in metrics))
    return state, result
