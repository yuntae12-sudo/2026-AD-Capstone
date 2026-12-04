"""Actor-state inference adapter used by the preserved KEEP/FOLLOW experiments."""

def model_proposer(actor, seed, deterministic, device):
    """GPU policy inference, CPU simulator; no mixed-device JIT arguments."""
    import jax
    from autonav.planning.sac.policy import Policy, proposal_from_action

    with jax.default_device(device):
        if any(
            getattr(x, "device", None) != device
            for x in jax.tree_util.tree_leaves(actor.params)
        ):
            raise ValueError("policy parameters must be placed on the inference device")
        policy = Policy(actor, seed=seed, deterministic=deterministic)

    def propose(environment, token):
        with jax.default_device(device):
            raw = policy.action(environment._boundary().sac_observation)
        return proposal_from_action(environment, token, raw)

    return policy, propose
