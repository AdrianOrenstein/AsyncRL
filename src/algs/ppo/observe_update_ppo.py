"""Update-observing Semi-MDP PPO: appends rollout schedule bits from the agent's own buffer slot."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from algs.ppo.semi_mdp_ppo import SemiMDPPPO
from flax import struct
from sim.sim import encode_update_schedule, schedule_bit_count


@struct.dataclass
class UpdateObservingPPO(SemiMDPPPO):
    """Semi-MDP PPO whose perceive reads its own rollout buffer slot to observe upcoming updates."""

    @staticmethod
    def schedule_bit_count(rollout_steps: int) -> int:
        """Return the number of binary bits needed to represent rollout_steps slots."""
        return schedule_bit_count(rollout_steps)

    @staticmethod
    def encode_update_schedule(observation: jax.Array, slot: jax.Array | int, rollout_steps: int) -> jax.Array:
        """Append binary rollout-slot bits plus the penultimate-step flag to observation."""
        return encode_update_schedule(observation, slot, rollout_steps)

    @classmethod
    def _encoded_observation_shape(cls, agent_config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        extra_dim = cls.schedule_bit_count(agent_config.rollout_steps) + 1
        return (math.prod(obs_shape) + extra_dim,)

    def _encode_observation(self, environment_observation: jax.Array) -> jax.Array:
        # Cursor 0 runs right before the blocking update, so map cursor i to schedule slot (i - 1) mod K.
        k = self.ppo.agent_config.rollout_steps
        decision_slot = (self.ppo.buffer_state[0] - jnp.int32(1)) % jnp.int32(k)
        return self.encode_update_schedule(environment_observation, decision_slot, k)

    def _encode_next_observation(self, environment_observation: jax.Array) -> jax.Array:
        # Next observation of cursor i matches the encoded observation of cursor (i + 1) mod K.
        k = self.ppo.agent_config.rollout_steps
        next_slot = self.ppo.buffer_state[0] % jnp.int32(k)
        return self.encode_update_schedule(environment_observation, next_slot, k)


__all__ = ["UpdateObservingPPO"]
