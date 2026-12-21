"""Semi-MDP missed-interaction reward accumulation and reusable SemiMDP agent design mixin."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from interfaces import AgentAsyncInterface
from sim.sim import EnvTransition


def replace_missed_interaction(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Replace the pending observation and reward with the newest environment step."""
    del env_steps, agent_discount_factor
    _, _, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    return observation, reward, previous_done | done, info


def accumulate_discounted_reward(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Keep the newest observation while discounting and summing missed rewards."""
    _, previous_reward, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    discount = agent_discount_factor ** env_steps.astype(jnp.float32)
    return (
        observation,
        previous_reward + discount * reward,
        previous_done | done,
        info,
    )


@struct.dataclass
class SemiMDP(AgentAsyncInterface):
    """Agent design mixin enabling Semi-MDP gamma**duration discounting and missed-reward accumulation."""

    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=True)
    on_missed_interaction: Callable[..., EnvTransition] = struct.field(
        pytree_node=False, kw_only=True, default=accumulate_discounted_reward
    )

    @classmethod
    def init(cls, *args: Any, **kwargs: Any) -> tuple[Any, jax.Array]:
        """Initialize agent defaulting agent_discount_factor to config.gamma."""
        config = args[0] if args else kwargs.get("config", kwargs.get("agent_config"))
        if hasattr(config, "gamma"):
            kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().init(*args, **kwargs)


__all__ = [
    "SemiMDP",
    "accumulate_discounted_reward",
    "replace_missed_interaction",
]
