from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from algs.ppo.ppo import PPO


@struct.dataclass
class SemiMDPPPO(PPO):
    """Semi-MDP PPO discounting transitions by elapsed ticks between consecutive actions."""

    last_dt: jax.Array = struct.field(default_factory=lambda: jnp.int32(1), repr=False)

    @classmethod
    def _buffer_prototype(cls, flat_obs: jax.Array, **kwargs: Any) -> dict[str, jax.Array]:
        return {**super()._buffer_prototype(flat_obs, **kwargs), "duration": jnp.float32(1.0)}

    def _store_transition(
        self,
        obs: jax.Array,
        reward: Any,
        done: Any,
        info: dict[str, Any] | None = None,
    ) -> SemiMDPPPO:
        """Store standard PPO outcome fields plus elapsed duration in ticks between actions."""
        previous_index = self.cursor % jnp.int32(self.rollout_steps)
        inference_dt = jnp.maximum(jnp.int32(1), jnp.int32(self.perceive_ticks) + jnp.int32(self.act_ticks))
        agent_duration = self.last_dt.astype(jnp.float32) / inference_dt.astype(jnp.float32)
        duration = jnp.float32(agent_duration if (info is None or "duration" not in info) else info["duration"])
        agent = super()._store_transition(obs, reward, done, info)
        next_buffer = agent.buffer | {"duration": agent.buffer["duration"].at[previous_index].set(duration)}
        return agent.replace(buffer=next_buffer)

    def step(
        self,
        obs: jax.Array,
        reward: Any = None,
        done: Any = False,
        info: dict[str, Any] | None = None,
    ) -> tuple[SemiMDPPPO, jax.Array, dict[str, Any]]:
        """Run one blocking PPO step and record emitted dt for discounting the resulting transition."""
        agent, action, step_info = super().step(obs, reward, done, info)
        return agent.replace(last_dt=jnp.int32(step_info["dt"])), action, step_info

    def _discounts(self, batch: dict[str, jax.Array]) -> jax.Array:
        """Discount each Semi-MDP transition bootstrap and GAE trace by gamma ** duration."""
        return jnp.float32(self.gamma) ** batch["duration"].astype(jnp.float32)
