from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from interfaces.async_interface import AgentAsyncInterface


def schedule_bit_count(update_period: int) -> int:
    """Return the number of binary bits needed to represent update_period steps."""
    return max(1, math.ceil(math.log2(max(1, int(update_period)))))


def encode_update_schedule(observation: jax.Array, step_index: jax.Array | int, update_period: int) -> jax.Array:
    """Append binary update-counter bits plus a next-step update flag to observation."""
    period = max(1, int(update_period))
    num_bits = schedule_bit_count(period)
    wrapped_step_index = jnp.int32(step_index) % jnp.int32(period)
    shifts = jnp.arange(num_bits, dtype=jnp.int32)
    bits = ((wrapped_step_index >> shifts) & 1).astype(jnp.float32)
    is_penultimate = (wrapped_step_index == jnp.int32(period - 1)).astype(jnp.float32)[None]
    return jnp.concatenate([jnp.asarray(observation, dtype=jnp.float32).reshape(-1), bits, is_penultimate])


@struct.dataclass
class ObserveUpdate(AgentAsyncInterface):
    """Agent design mixin appending binary update-schedule features to observations."""

    @staticmethod
    def schedule_bit_count(update_period: int) -> int:
        """Return the number of binary bits needed to represent update_period steps."""
        return schedule_bit_count(update_period)

    @staticmethod
    def encode_update_schedule(observation: jax.Array, step_index: jax.Array | int, update_period: int) -> jax.Array:
        """Append binary update-counter bits plus a next-step update flag to observation."""
        return encode_update_schedule(observation, step_index, update_period)

    @classmethod
    def _encoded_observation_shape(cls, config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        period = cls._update_period_from_config(config) if hasattr(cls, "_update_period_from_config") else 1
        extra_dim = schedule_bit_count(period) + 1
        return (math.prod(obs_shape) + extra_dim,)

    def _encode_observation(self, environment_observation: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        base_obs = super()._encode_observation(environment_observation, *args, **kwargs)
        period = self._update_period() if hasattr(self, "_update_period") else 1
        cursor = self._schedule_cursor() if hasattr(self, "_schedule_cursor") else jnp.int32(0)
        decision_step_index = (cursor - jnp.int32(1)) % jnp.int32(period)
        return encode_update_schedule(base_obs, decision_step_index, period)

    def _encode_next_observation(self, environment_observation: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        base_obs = super()._encode_observation(environment_observation, *args, **kwargs)
        period = self._update_period() if hasattr(self, "_update_period") else 1
        cursor = self._schedule_cursor() if hasattr(self, "_schedule_cursor") else jnp.int32(0)
        next_step_index = cursor % jnp.int32(period)
        return encode_update_schedule(base_obs, next_step_index, period)


__all__ = [
    "ObserveUpdate",
    "encode_update_schedule",
    "schedule_bit_count",
]
