"""Mask-aware categorical PPO with candidate-bound agent/lane embeddings."""
import jax
import jax.numpy as jnp
from flax import linen as nn
import numpy as np

from autonav.planning.sac.networks import Encoder, ItemMLP, masked_pool


def network_input(observation):
    return dict(
        core=dict(features=dict(observation.core.features),
                  field_masks=dict(observation.core.field_masks),
                  item_masks=dict(observation.core.item_masks)),
        candidate_commands=observation.candidate_commands,
        candidate_command_field_mask=observation.candidate_command_field_mask,
        candidate_agent_slots=observation.candidate_agent_slots,
        candidate_lane_slots=observation.candidate_lane_slots,
        action_mask=observation.action_mask,
    )


def stack_observations(observations):
    return jax.tree_util.tree_map(
        lambda *xs: np.stack(xs), *[network_input(o) for o in observations]
    )


def gather_slots(embeddings, slots):
    """Batch [B,N,D] -> [B,...,D]; absent slots have zero embeddings."""
    selected = jax.vmap(lambda e, s: e[jnp.maximum(s, 0)])(embeddings, slots)
    return jnp.where((slots >= 0)[..., None], selected, 0.0)


class ActorCritic(nn.Module):
    @nn.compact
    def __call__(self, observation):
        core = observation["core"]
        context = Encoder(name="scene_encoder")(core)

        def items(name):
            x = jnp.where(core["field_masks"][name], core["features"][name], 0)
            return jnp.concatenate([
                x, core["field_masks"][name].astype(jnp.float32),
                core["item_masks"][name][..., None].astype(jnp.float32),
            ], axis=-1)

        agents = jnp.swapaxes(items("agents"), -3, -2)
        agents = agents.reshape((*agents.shape[:-2], -1))
        agents = ItemMLP(name="bound_agents")(agents)
        lane_points = ItemMLP(name="bound_lane_points")(items("lanes"))
        lanes = ItemMLP(name="bound_lanes")(
            masked_pool(lane_points, core["item_masks"]["lanes"])
        )
        agent_slots = observation["candidate_agent_slots"]
        lane_slots = observation["candidate_lane_slots"]
        bound_agents = gather_slots(agents, agent_slots)
        bound_agents = bound_agents.reshape((*bound_agents.shape[:-2], -1))
        bound_lanes = gather_slots(lanes, lane_slots)
        mask = observation["candidate_command_field_mask"]
        candidates = jnp.concatenate([
            jnp.where(mask, observation["candidate_commands"], 0),
            mask.astype(jnp.float32), bound_agents,
            (agent_slots >= 0).astype(jnp.float32), bound_lanes,
            (lane_slots >= 0)[..., None].astype(jnp.float32),
        ], axis=-1)
        candidates = ItemMLP(name="candidate_encoder")(candidates)
        candidates = jnp.where(observation["action_mask"][..., None], candidates, 0)
        # Fixed candidate order preserves maneuver identity. No source IDs or
        # snapshot tokens enter these tensors. v1.2 specifies a shared 256x256
        # ReLU trunk inside PPO; these parameters are independent of SAC.
        x = jnp.concatenate([
            context, candidates.reshape((candidates.shape[0], -1)),
            observation["action_mask"].astype(jnp.float32),
        ], axis=-1)
        for i in range(2):
            x = nn.relu(nn.Dense(256, name=f"shared_hidden_{i}")(x))
        logits = nn.Dense(5, kernel_init=nn.initializers.orthogonal(0.01),
                          name="actor_logits")(x)
        value = nn.Dense(1, name="value")(x)[..., 0]
        return logits, value
