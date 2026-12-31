"""CartPole and Crosswalk setup and reward discounting for real-time decisions."""

from typing import Literal

import jax
import jax.numpy as jnp
from async_rl.async_environment import AsyncEnvironment
from gymnax.environments.classic_control.cartpole import CartPole

from .crosswalk import STAY, CrosswalkEnv


class CartPoleEnv(CartPole):
    """Use Gymnax CartPole-v1 dynamics without resetting inside step()."""

    def step(self, key: jax.Array, state, action: jax.Array, params=None):
        if params is None:
            params = self.default_params

        # Gymnax 1.1 step_env leaves the time limit to its outer step method.
        obs, next_state, reward, terminated, _ = self.step_env(key, state, action, params)
        truncated = self.is_truncated(next_state, params) & ~terminated
        info = {"terminated": terminated, "truncated": truncated}
        return obs, next_state, reward, terminated | truncated, info


def make_environment(
    name: Literal["CartPole-v1", "Crosswalk-v0"],
    *,
    variant: Literal["blocking", "a_plus_1", "2a"] = "a_plus_1",
) -> AsyncEnvironment:
    """Pass the agent's variant so 2A holds its chosen action for the entire update."""
    if variant not in ("blocking", "a_plus_1", "2a"):
        raise ValueError(f"Unknown update variant: {variant}")

    if name == "CartPole-v1":
        base_env = CartPoleEnv()
        default_action = "repeat_last"
    elif name == "Crosswalk-v0":
        base_env = CrosswalkEnv()
        default_action = "repeat_last" if variant == "2a" else STAY
    else:
        raise ValueError(f"Unknown environment: {name}")

    return AsyncEnvironment(
        env=base_env,
        env_config=base_env.default_params,
        default_action=default_action,
        ticks_per_step=1,
        step_duration=0,
    )


def discount_rewards(rewards: jax.Array, gamma: float) -> jax.Array:
    """Discount a zero-padded reward sequence: sum_{k=0}^{n-1} gamma^k * rewards[k]."""
    gamma = jnp.asarray(gamma, dtype=jnp.float32)
    weights = gamma ** jnp.arange(rewards.shape[0], dtype=jnp.float32)
    return jnp.dot(weights, rewards)
