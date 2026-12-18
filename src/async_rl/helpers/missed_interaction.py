"""Missed-interaction hooks for reconciling overwritten environment steps."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

Transition = tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


def replace_missed_interaction(
    previous_transition: Transition,
    next_transition: Transition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> Transition:
    """Replace the pending observation and reward with the newest environment step.

    Args:
        previous_transition: Pending (observation, reward, done, info) tuple.
        next_transition: New (observation, reward, done, info) tuple from the wrapped environment.
        env_steps: Count of environment steps accumulated before next_transition.
        agent_discount_factor: Discount factor used when accumulating rewards from missed environment steps.

    Returns:
        Updated (observation, reward, done, info) tuple holding the newest environment step.
    """
    del env_steps, agent_discount_factor
    _, _, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    return observation, reward, previous_done | done, info


def accumulate_discounted_reward(
    previous_transition: Transition,
    next_transition: Transition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> Transition:
    """Keep the newest observation while discounting and summing missed rewards.

    Args:
        previous_transition: Pending (observation, reward, done, info) tuple.
        next_transition: New (observation, reward, done, info) tuple from the wrapped environment.
        env_steps: Count of environment steps accumulated before next_transition.
        agent_discount_factor: Discount factor used when accumulating rewards from missed environment steps.

    Returns:
        Updated (observation, reward, done, info) tuple with discounted reward accumulated.
    """
    _, previous_reward, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    discount = agent_discount_factor ** env_steps.astype(jnp.float32)
    return (
        observation,
        previous_reward + discount * reward,
        previous_done | done,
        info,
    )
