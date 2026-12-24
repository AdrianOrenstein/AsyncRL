"""Brax MuJoCo adapter implementing the unified AsyncRL Env interface."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from brax import envs as brax_envs
from brax.envs.wrappers.training import EpisodeWrapper

from envs.environment import Env, EnvReset, EnvStep


class BraxEnv(Env):
    """Wrap a registered Brax environment with a fixed episode length and terminated/truncated split."""

    def __init__(
        self,
        env_name: str,
        backend: str = "mjx",
        episode_length: int = 1000,
        action_repeat: int = 1,
    ) -> None:
        """Build the Brax environment and record observation and continuous action spaces."""
        env = brax_envs.get_environment(env_name=env_name, backend=backend)
        env = EpisodeWrapper(env, episode_length=episode_length, action_repeat=action_repeat)
        self._env = env
        self.env_name = env_name
        self.backend = backend
        self.episode_length = episode_length

        self.observation_shape = (int(env.observation_size),)
        self.action_shape = (int(env.action_size),)
        self.action_low = jnp.full((int(env.action_size),), -1.0, dtype=jnp.float32)
        self.action_high = jnp.full((int(env.action_size),), 1.0, dtype=jnp.float32)

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset:
        """Reset the Brax environment and return the initial observation and physics state."""
        del params
        state = self._env.reset(key)
        return EnvReset(observation=jnp.asarray(state.obs, dtype=jnp.float32), state=state)

    def step(self, key: jax.Array, state: Any, action: jax.Array, params: Any = None) -> EnvStep:
        """Step the Brax physics pipeline and split done into terminated and truncated."""
        del key, params
        next_state = self._env.step(state, jnp.asarray(action, dtype=jnp.float32))
        truncation = next_state.info.get("truncation", jnp.asarray(0.0, dtype=jnp.float32))
        truncated = jnp.asarray(truncation).reshape(()) > 0.5
        done = jnp.asarray(next_state.done).reshape(()) > 0.5
        terminated = done & (~truncated)
        return EnvStep(
            observation=jnp.asarray(next_state.obs, dtype=jnp.float32),
            state=next_state,
            reward=jnp.asarray(next_state.reward, dtype=jnp.float32).reshape(()),
            terminated=terminated,
            truncated=truncated,
            info={"truncated": truncated, "terminated": terminated},
        )


def make_brax(
    env_name: str,
    backend: str = "mjx",
    episode_length: int = 1000,
    action_repeat: int = 1,
) -> BraxEnv:
    """Create a BraxEnv by registered Brax name and physics backend."""
    return BraxEnv(env_name=env_name, backend=backend, episode_length=episode_length, action_repeat=action_repeat)


__all__ = ["BraxEnv", "make_brax"]
