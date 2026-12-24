"""Gymnax adapter implementing the unified AsyncRL Env interface."""

from __future__ import annotations

from typing import Any

import gymnax
import jax
import jax.numpy as jnp

from envs.environment import Env, EnvReset, EnvStep


class GymnaxEnv(Env):
    """Wrap a Gymnax environment behind EnvReset and EnvStep with terminated/truncated split."""

    def __init__(self, env: Any, params: Any = None) -> None:
        """Read observation and action spaces from the Gymnax environment."""
        self._env = env
        self._params = env.default_params if params is None else params
        if not hasattr(self._params, "max_steps_in_episode"):
            raise ValueError(f"{env.name}: params lack max_steps_in_episode; cannot split terminated and truncated.")
        self.episode_length = int(self._params.max_steps_in_episode)
        self.observation_shape = tuple(env.observation_space(self._params).shape)
        action_space = env.action_space(self._params)
        if hasattr(action_space, "n"):
            self.num_actions = int(action_space.n)
        else:
            self.action_shape = tuple(action_space.shape)
            self.action_low = jnp.asarray(action_space.low, dtype=jnp.float32)
            self.action_high = jnp.asarray(action_space.high, dtype=jnp.float32)

    @property
    def default_params(self) -> Any:
        """Return the Gymnax EnvParams configured for this wrapper."""
        return self._params

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset:
        """Reset the Gymnax environment without internal auto-reset."""
        env_params = self._params if params is None else params
        observation, state = self._env.reset_env(key, env_params)
        return EnvReset(observation=jnp.asarray(observation, dtype=jnp.float32), state=state)

    def step(self, key: jax.Array, state: Any, action: Any, params: Any = None) -> EnvStep:
        """Step the Gymnax environment and split done into terminated and truncated."""
        env_params = self._params if params is None else params
        observation, next_state, reward, done, info = self._env.step_env(key, state, action, env_params)
        done_flag = jnp.asarray(done, dtype=jnp.bool_)
        truncated = done_flag & (next_state.time >= env_params.max_steps_in_episode)
        return EnvStep(
            observation=jnp.asarray(observation, dtype=jnp.float32),
            state=next_state,
            reward=jnp.asarray(reward, dtype=jnp.float32),
            terminated=done_flag & (~truncated),
            truncated=truncated,
            info=dict(info),
        )


def make_gymnax(env_name: str) -> GymnaxEnv:
    """Create a GymnaxEnv by registered Gymnax environment name."""
    raw_env, env_params = gymnax.make(env_name)
    return GymnaxEnv(raw_env, env_params)


__all__ = ["GymnaxEnv", "make_gymnax"]
