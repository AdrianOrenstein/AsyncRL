"""Semi-MDP PPO: subclasses AsyncPPO with per-transition duration and gamma**duration GAE."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from algs.ppo.ppo import AsyncPPO
from flax import struct


@struct.dataclass
class SemiMDPPPO(AsyncPPO):
    """Asynchronous Semi-MDP PPO storing elapsed environment steps per transition."""

    @staticmethod
    def calculate_semi_mdp_gae(
        trajectory_batch: Any,
        next_values: jax.Array,
        discount_factor: float | jax.Array,
        trace_decay: float | jax.Array,
        durations: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute generalized advantage estimates with per-transition discount_factor**duration.

        Args:
            trajectory_batch: Rollout Transition batch with reward, value, terminated, and done arrays.
            next_values: Critic value estimates at next observations.
            discount_factor: Per-environment-step discount factor.
            trace_decay: Generalized advantage estimation lambda parameter.
            durations: Integer count of elapsed environment steps for each transition.

        Returns:
            Tuple of (advantages, value_targets) arrays for the rollout batch.
        """

        def _accumulate_advantage(
            running_advantage: jax.Array,
            step_tuple: tuple[Any, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            transition, next_value, duration = step_tuple
            step_discount = jnp.float32(discount_factor) ** duration.astype(jnp.float32)
            temporal_difference_error = (
                transition.reward + step_discount * next_value * (1 - transition.terminated) - transition.value
            )
            running_advantage = (
                temporal_difference_error + step_discount * trace_decay * (1 - transition.done) * running_advantage
            )
            return running_advantage, running_advantage

        _, advantages = jax.lax.scan(
            _accumulate_advantage,
            jnp.zeros(()),
            (trajectory_batch, next_values, durations),
            reverse=True,
            unroll=16,
        )
        return advantages, advantages + trajectory_batch.value

    advantage_fn: Callable[..., tuple[jax.Array, jax.Array]] = struct.field(
        pytree_node=False, kw_only=True, default=calculate_semi_mdp_gae
    )
    include_duration: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def _extra_dummy_items(cls) -> tuple[jax.Array, ...]:
        return (jnp.ones((), dtype=jnp.int32),)

    @classmethod
    def create(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SemiMDPPPO, jax.Array]:
        """Initialize SemiMDPPPO defaulting agent_discount_factor to agent_config.gamma.

        Args:
            agent_config: PPO hyperparameter configuration.
            action_dim: Action space dimension.
            continuous: True for continuous action spaces, False for discrete.
            obs_shape: Raw environment observation shape.
            rng: JAX PRNG key.
            **kwargs: Optional AsyncPPO keyword overrides.

        Returns:
            Tuple of initialized SemiMDPPPO instance and updated PRNG key.
        """
        kwargs.setdefault("agent_discount_factor", float(agent_config.gamma))
        return super().create(agent_config, action_dim, continuous, obs_shape, rng, **kwargs)


__all__ = ["SemiMDPPPO"]
