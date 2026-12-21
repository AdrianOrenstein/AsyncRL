"""Semi-MDP TreeQN discounting n-step returns by gamma**duration."""

from __future__ import annotations

from typing import Any

import jax
from algs.treeqn.sync_treeqn import TreeQNConfig
from algs.treeqn.treeqn import AsyncTreeQN
from flax import struct


@struct.dataclass
class SemiMDPTreeQN(AsyncTreeQN):
    """Asynchronous Semi-MDP TreeQN discounting n-step returns by gamma**duration."""

    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def create(
        cls,
        config: TreeQNConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SemiMDPTreeQN, jax.Array]:
        """Initialize SemiMDPTreeQN defaulting agent_discount_factor to config.gamma."""
        kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().create(config, action_dim, obs_shape, rng, **kwargs)


__all__ = ["SemiMDPTreeQN"]
