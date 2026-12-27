from __future__ import annotations

from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
from flax import struct

from algs.ppo.ppo_async import AsyncPPO


@struct.dataclass
class AsyncPPOObservingUpdate(AsyncPPO):
    """Async PPO appending binary rollout-counter bits and an optional pre-update bit to observations."""

    count_direction: ClassVar[Literal["up", "down"]] = "up"
    include_update_bit: ClassVar[bool] = True

    @classmethod
    def _formatted_obs_prototype(cls, obs: jax.Array, rollout_steps: int) -> jax.Array:
        num_bits = max(1, (int(rollout_steps) - 1).bit_length())
        extra_bit = 1 if cls.include_update_bit else 0
        return jnp.zeros(jnp.asarray(obs).size + num_bits + extra_bit, dtype=jnp.float32)

    def _format_obs(self, obs: jax.Array) -> jax.Array:
        """Append log2(K) binary counter bits (counting up or down) and optional pre-update bit."""
        k_int = jnp.int32(self.rollout_steps)
        at_pre_update = (self.cursor > 0) & ((self.cursor % k_int) == 0)
        up_count = jnp.maximum(jnp.int32(0), self.cursor - jnp.int32(1)) % k_int
        counter = up_count if self.count_direction == "up" else (k_int - jnp.int32(1)) - up_count
        num_bits = max(1, (self.rollout_steps - 1).bit_length())
        index_bits = ((counter >> jnp.arange(num_bits, dtype=jnp.int32)) & 1).astype(jnp.float32)
        flat = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)
        if not self.include_update_bit:
            return jnp.concatenate((flat, index_bits))
        update_flag = (at_pre_update & (jnp.int32(self.learn_ticks) > 0)).astype(jnp.float32)[None]
        return jnp.concatenate((flat, index_bits, update_flag))


@struct.dataclass
class AsyncPPOCountDownWithBit(AsyncPPOObservingUpdate):
    """Async PPO counting down from K - 1 to 0 with the extra pre-update indicator bit."""

    count_direction: ClassVar[Literal["up", "down"]] = "down"
    include_update_bit: ClassVar[bool] = True


@struct.dataclass
class AsyncPPOCountUpNoBit(AsyncPPOObservingUpdate):
    """Async PPO counting up from 0 to K - 1 without the extra pre-update indicator bit."""

    count_direction: ClassVar[Literal["up", "down"]] = "up"
    include_update_bit: ClassVar[bool] = False


@struct.dataclass
class AsyncPPOCountDownNoBit(AsyncPPOObservingUpdate):
    """Async PPO counting down from K - 1 to 0 without the extra pre-update indicator bit."""

    count_direction: ClassVar[Literal["up", "down"]] = "down"
    include_update_bit: ClassVar[bool] = False


ObserveUpdatePPO = AsyncPPOObservingUpdate
