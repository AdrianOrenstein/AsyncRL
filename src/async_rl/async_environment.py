from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from envs.environment import Env


class AsyncEnvironmentState(NamedTuple):
    """State carried across steps of AsyncEnvironment and its wrapped environment."""

    # Current simulation time in ticks.
    time: jax.Array

    # State of wrapped environment.
    environment_state: Any

    # Last (observation, reward, done, info) tuple returned by the wrapped environment.
    last_transition: tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


class AsyncEnvironment:
    """Wrap a pure-JAX Env or Gymnax environment to change the tick-rate of the agent and environment.

    For all of the ticks that we add to the agent, the environment is expecting an action but repeating the same observations back.
    This can be thought of as the agent viewing the old data again and again, and the environment doesn't listen until it reads the buffer and actually steps.
    """

    def __init__(
        self,
        env: Any,
        agent_tick_rate: int | jax.Array = 1,
        environment_tick_rate: int | jax.Array = 1,
    ):
        """Initialize the asynchronous environment around an Env or Gymnax environment."""
        if isinstance(environment_tick_rate, int) and environment_tick_rate <= 0:
            raise ValueError("environment_tick_rate must be positive.")
        if isinstance(agent_tick_rate, int) and agent_tick_rate <= 0:
            raise ValueError("agent_tick_rate must be positive.")
        self._env = env
        self._is_unified_env = isinstance(env, Env)
        self.environment_tick_rate = environment_tick_rate
        self.agent_tick_rate = agent_tick_rate

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attribute lookups to the wrapped environment."""
        return getattr(self._env, name)

    def _reset_wrapped(self, key: jax.Array, environment_config: Any = None) -> tuple[jax.Array, Any]:
        if self._is_unified_env:
            reset_result = self._env.reset(key, environment_config)
            return reset_result.observation, reset_result.state
        return self._env.reset(key, environment_config)

    def _sample_action(self, key: jax.Array, environment_config: Any = None) -> jax.Array:
        if self._is_unified_env:
            return self._env.sample_action(key)
        return self._env.action_space(environment_config).sample(key)

    def step_wrapped(
        self,
        key: jax.Array,
        inner_state: Any,
        action: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, Any, jax.Array, jax.Array, dict[str, Any]]:
        """Advance the wrapped environment by one real step and normalize its 5-tuple output."""
        if self._is_unified_env:
            step_result = self._env.step(key, inner_state, action, environment_config)
            done = step_result.terminated | step_result.truncated
            env_info = {
                **step_result.info,
                "terminated": step_result.terminated,
                "truncated": step_result.truncated,
            }
            return step_result.observation, step_result.state, step_result.reward, done, env_info
        return self._env.step(key, inner_state, action, environment_config)

    def reset(
        self,
        key: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncEnvironmentState]:
        """Reset the wrapped environment and initialize the asynchronous environment state.

        Args:
            key: JAX PRNG key.
            environment_config: Optional configuration forwarded to the wrapped environment (None uses env defaults).

        Returns:
            Tuple of the initial observation and AsyncEnvironmentState.
        """
        observation, environment_state = self._reset_wrapped(key, environment_config)
        sample_action = self._sample_action(key, environment_config)
        obs_spec, _, rew_spec, done_spec, info_spec = jax.eval_shape(
            self.step_wrapped, key, environment_state, sample_action, environment_config
        )
        initial_transition = (
            jnp.asarray(observation, dtype=obs_spec.dtype),
            jnp.zeros(rew_spec.shape, dtype=rew_spec.dtype),
            jnp.zeros(done_spec.shape, dtype=done_spec.dtype),
            jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), info_spec),
        )
        env_state = AsyncEnvironmentState(
            time=jnp.int32(0),
            environment_state=environment_state,
            last_transition=initial_transition,
        )
        return observation, env_state

    def step(
        self,
        key: jax.Array,
        env_state: AsyncEnvironmentState,
        action: jax.Array | int | float,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncEnvironmentState, jax.Array, jax.Array, dict[str, Any]]:
        """Step forward one tick and step the wrapped environment according to the tick-rate ratio."""
        chosen_action = jnp.asarray(action)
        env_rate = jnp.int32(self.environment_tick_rate)
        agent_rate = jnp.int32(self.agent_tick_rate)
        base_rate = jnp.maximum(agent_rate, env_rate)
        new_time = env_state.time + jnp.int32(1)
        new_observation = (new_time * env_rate) // base_rate > (env_state.time * env_rate) // base_rate

        def _do_step(_):
            obs, next_st, rew, done, env_info = self.step_wrapped(
                key, env_state.environment_state, chosen_action, environment_config
            )
            return next_st, (obs, rew, done, env_info)

        def _no_step(_):
            return env_state.environment_state, env_state.last_transition

        next_inner_state, transition = jax.lax.cond(new_observation, _do_step, _no_step, None)
        observation, reward, done, env_info = transition
        next_env_state = AsyncEnvironmentState(
            time=new_time,
            environment_state=next_inner_state,
            last_transition=transition,
        )
        return (
            observation,
            next_env_state,
            reward,
            done,
            {**env_info, "time": new_time, "new_observation": new_observation},
        )
