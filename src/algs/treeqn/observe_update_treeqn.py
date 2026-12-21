"""Update-observing Semi-MDP TreeQN appending rollout update-schedule features."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from algs.treeqn.semi_mdp_treeqn import SemiMDPTreeQN
from algs.treeqn.sync_treeqn import TreeQNConfig
from flax import struct
from sim.sim import RunningStats, encode_update_schedule, schedule_bit_count


@struct.dataclass
class UpdateObservingTreeQN(SemiMDPTreeQN):
    """Semi-MDP TreeQN whose perceive appends rollout update-schedule features."""

    @classmethod
    def _encoded_observation_shape(cls, config: TreeQNConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        extra_dim = schedule_bit_count(config.nsteps) + 1
        return (math.prod(obs_shape) + extra_dim,)

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        norm_obs = self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)
        k = self.treeqn_config.nsteps
        decision_slot = (self.rollout_buffer.cursor - jnp.int32(1)) % jnp.int32(k)
        return encode_update_schedule(norm_obs, decision_slot, k)

    def _encode_next_observation(
        self, environment_observation: jax.Array, stats: RunningStats | None = None
    ) -> jax.Array:
        norm_obs = self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)
        k = self.treeqn_config.nsteps
        next_slot = self.rollout_buffer.cursor % jnp.int32(k)
        return encode_update_schedule(norm_obs, next_slot, k)


__all__ = ["UpdateObservingTreeQN"]
