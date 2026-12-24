from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from algs.ppo.ppo_semi_mdp import SemiMDPPPO


@struct.dataclass
class ObserveUpdatePPO(SemiMDPPPO):
    """Semi-MDP PPO appending binary rollout-progress bits and a pre-update indicator to observations."""

    @classmethod
    def init(
        cls,
        action_dim: int,
        obs: jax.Array,
        rng_key: jax.Array,
        *,
        rollout_steps: int = 64,
        **kwargs: Any,
    ) -> ObserveUpdatePPO:
        """Expand observation width for binary rollout-index bits and the pre-update flag."""
        num_bits = max(1, (int(rollout_steps) - 1).bit_length())
        augmented = jnp.zeros(jnp.asarray(obs).size + num_bits + 1, dtype=jnp.float32)
        return super().init(action_dim, augmented, rng_key, rollout_steps=rollout_steps, **kwargs)

    def _format_obs(self, obs: jax.Array) -> jax.Array:
        """Append binary rollout-index bits and the pre-update flag to flat observations."""
        buffer_index = self.cursor % jnp.int32(self.rollout_steps)
        num_bits = max(1, (self.rollout_steps - 1).bit_length())
        index_bits = ((buffer_index >> jnp.arange(num_bits, dtype=jnp.int32)) & 1).astype(jnp.float32)
        update_flag = ((self.cursor > 0) & (buffer_index == 0) & (jnp.int32(self.learn_ticks) > 0)).astype(
            jnp.float32
        )[None]
        return jnp.concatenate((jnp.asarray(obs, dtype=jnp.float32).reshape(-1), index_bits, update_flag))
