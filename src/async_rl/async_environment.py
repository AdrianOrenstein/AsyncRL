"""Pure-JAX asynchronous environment wrapper for Gymnax environments."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from gymnax.wrappers.purerl import GymnaxWrapper


class AsyncEnvironmentState(NamedTuple):
    """State carried across steps of AsyncEnvironment and its wrapped Gymnax environment."""

    # WallClock time in sim using ticks.
    time: jax.Array

    # State of wrapped Gymnax environment.
    environment_state: Any

    # Most recent observation returned when no environment boundary is crossed.
    last_observation: jax.Array


class AsyncEnvironment(GymnaxWrapper):
    """Wrap a Gymnax environment with a fixed-rate tick clock and an environment busy action."""

    def __init__(
        self,
        env: Any,
        busy_action: int | float | jax.Array,
        environment_step_per_ticks: int | jax.Array = 1,
    ):
        """Initialize the asynchronous environment around a Gymnax environment.

        Args:
            env: Gymnax environment to wrap.
            busy_action: Action executed by the environment when a step boundary occurs while action is None
                (for example, the NOOP index in ALE or zero torque in continuous control).
            environment_step_per_ticks: Ticks elapsed for one step of the wrapped environment.
        """
        super().__init__(env)
        self.busy_action = busy_action
        self.environment_step_per_ticks = environment_step_per_ticks

    def reset(
        self,
        key: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncEnvironmentState]:
        """Reset the wrapped environment and initialize the asynchronous environment state.

        Args:
            key: JAX PRNG key.
            environment_config: Optional configuration forwarded to the wrapped Gymnax environment (None uses env defaults).

        Returns:
            Tuple of the initial observation and AsyncEnvironmentState.
        """
        observation, environment_state = self._env.reset(key, environment_config)
        env_state = AsyncEnvironmentState(
            time=jnp.int32(0),
            environment_state=environment_state,
            last_observation=jnp.asarray(observation),
        )
        return observation, env_state

    def step(
        self,
        key: jax.Array,
        env_state: AsyncEnvironmentState,
        action: jax.Array | None = None,
        environment_config: Any = None,
        *,
        dt: int | jax.Array = 1,
    ) -> tuple[jax.Array, AsyncEnvironmentState, jax.Array, jax.Array, dict[str, Any]]:
        """Advance wall-clock time by dt ticks and step the wrapped environment once if a boundary is crossed.

        When action is None (the agent is busy and sends no action), the environment executes busy_action.

        Args:
            key: JAX PRNG key.
            env_state: Current AsyncEnvironmentState.
            action: Action sent by the agent, or None to play busy_action.
            environment_config: Optional configuration forwarded to the wrapped Gymnax environment (None uses env defaults).
            dt: Integer ticks to advance the wall-clock (defaults to 1).

        Returns:
            Standard Gymnax five-tuple of observation, next AsyncEnvironmentState,
            reward, done flag, and info dictionary containing obs_ready.
        """
        effective_action = jnp.asarray(self.busy_action if action is None else action)
        period = jnp.int32(self.environment_step_per_ticks)
        new_time = env_state.time + jnp.int32(dt)
        obs_ready = (new_time // period) > (env_state.time // period)

        obs_spec, _, rew_spec, done_spec, info_spec = jax.eval_shape(
            self._env.step, key, env_state.environment_state, effective_action, environment_config
        )
        zero_info = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), info_spec)
        if "discount" in zero_info:
            zero_info = {**zero_info, "discount": jnp.ones_like(zero_info["discount"])}

        def _do_step(_):
            obs, next_env_st, rew, done, info = self._env.step(
                key, env_state.environment_state, effective_action, environment_config
            )
            return jnp.asarray(obs, dtype=obs_spec.dtype), next_env_st, rew, done, info

        def _no_step(_):
            return (
                jnp.asarray(env_state.last_observation, dtype=obs_spec.dtype),
                env_state.environment_state,
                jnp.zeros(rew_spec.shape, dtype=rew_spec.dtype),
                jnp.zeros(done_spec.shape, dtype=done_spec.dtype),
                zero_info,
            )

        observation, next_inner_state, reward, done, info = jax.lax.cond(obs_ready, _do_step, _no_step, None)
        next_env_state = AsyncEnvironmentState(
            time=new_time,
            environment_state=next_inner_state,
            last_observation=observation,
        )
        return observation, next_env_state, reward, done, {**info, "obs_ready": obs_ready}
