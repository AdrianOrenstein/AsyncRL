"""Update-schedule feature encoding and reusable ObserveUpdate agent design mixin."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from interfaces import AgentAsyncInterface


def schedule_bit_count(update_period: int) -> int:
    """Return the number of binary bits needed to represent update_period steps."""
    return max(1, math.ceil(math.log2(max(1, int(update_period)))))


def encode_update_schedule(observation: jax.Array, slot: jax.Array | int, update_period: int) -> jax.Array:
    """Append binary update-counter bits plus a next-step update flag to observation."""
    period = max(1, int(update_period))
    num_bits = schedule_bit_count(period)
    wrapped_slot = jnp.int32(slot) % jnp.int32(period)
    shifts = jnp.arange(num_bits, dtype=jnp.int32)
    bits = ((wrapped_slot >> shifts) & 1).astype(jnp.float32)
    is_penultimate = (wrapped_slot == jnp.int32(period - 1)).astype(jnp.float32)[None]
    return jnp.concatenate([jnp.asarray(observation, dtype=jnp.float32).reshape(-1), bits, is_penultimate])


@struct.dataclass
class ObserveUpdate(AgentAsyncInterface):
    """Agent design mixin appending binary update-schedule features to observations."""

    @staticmethod
    def schedule_bit_count(update_period: int) -> int:
        """Return the number of binary bits needed to represent update_period steps."""
        return schedule_bit_count(update_period)

    @staticmethod
    def encode_update_schedule(observation: jax.Array, slot: jax.Array | int, update_period: int) -> jax.Array:
        """Append binary update-counter bits plus a next-step update flag to observation."""
        return encode_update_schedule(observation, slot, update_period)

    @classmethod
    def _update_period_from_config(cls, config: Any) -> int:
        del config
        return 1

    def _update_period(self) -> int:
        return 1

    def _schedule_cursor(self) -> jax.Array:
        return jnp.int32(0)

    @classmethod
    def _encoded_observation_shape(cls, config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        extra_dim = schedule_bit_count(cls._update_period_from_config(config)) + 1
        return (math.prod(obs_shape) + extra_dim,)

    def _encode_observation(self, environment_observation: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        base_obs = super()._encode_observation(environment_observation, *args, **kwargs)
        period = self._update_period()
        decision_slot = (self._schedule_cursor() - jnp.int32(1)) % jnp.int32(period)
        return encode_update_schedule(base_obs, decision_slot, period)

    def _encode_next_observation(self, environment_observation: jax.Array, *args: Any, **kwargs: Any) -> jax.Array:
        base_obs = super()._encode_observation(environment_observation, *args, **kwargs)
        period = self._update_period()
        next_slot = self._schedule_cursor() % jnp.int32(period)
        return encode_update_schedule(base_obs, next_slot, period)


__all__ = [
    "ObserveUpdate",
    "encode_update_schedule",
    "schedule_bit_count",
]
