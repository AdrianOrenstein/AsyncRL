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
    """Wrap a Gymnax environment with integer rational tick rates."""

    def __init__(
        self,
        env: Any,
        environment_tick_rate: int | jax.Array = 1,
        agent_tick_rate: int | jax.Array = 1,
    ):
        """Initialize the asynchronous environment around a Gymnax environment."""
        super().__init__(env)
        if isinstance(environment_tick_rate, int) and environment_tick_rate <= 0:
            raise ValueError("environment_tick_rate must be positive.")
        if isinstance(agent_tick_rate, int) and agent_tick_rate <= 0:
            raise ValueError("agent_tick_rate must be positive.")
        self.environment_tick_rate = environment_tick_rate
        self.agent_tick_rate = agent_tick_rate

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
        action: jax.Array | int | float,
        environment_config: Any = None,
        *,
        dt: int | jax.Array = 1,
    ) -> tuple[jax.Array, AsyncEnvironmentState, jax.Array, jax.Array, dict[str, Any]]:
        """Step time by dt ticks and step the wrapped environment according to the tick-rate ratio."""
        chosen_action = jnp.asarray(action)
        env_rate = jnp.int32(self.environment_tick_rate)
        agent_rate = jnp.int32(self.agent_tick_rate)
        new_time = env_state.time + jnp.int32(dt)
        env_steps = (new_time * env_rate) // agent_rate - (env_state.time * env_rate) // agent_rate
        obs_ready = env_steps > 0

        obs_spec, _, rew_spec, done_spec, info_spec = jax.eval_shape(
            self._env.step, key, env_state.environment_state, chosen_action, environment_config
        )
        zero_info = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), info_spec)
        if "discount" in zero_info:
            zero_info = {**zero_info, "discount": jnp.ones_like(zero_info["discount"])}

        def _do_steps(_):
            # Step once using key directly to preserve exact Gymnax parity on 1:1 steps, then loop if env_steps > 1.
            obs0, next_st0, rew0, done0, info0 = self._env.step(
                key, env_state.environment_state, chosen_action, environment_config
            )
            init_carry = (
                jnp.int32(1),
                jnp.asarray(obs0, dtype=obs_spec.dtype),
                next_st0,
                jnp.asarray(rew0, dtype=rew_spec.dtype),
                jnp.asarray(done0, dtype=done_spec.dtype),
                info0,
            )

            def _cond(carry):
                return carry[0] < env_steps

            def _body(carry):
                step_idx, _, inner_st, _, prev_done, _ = carry
                step_key = jax.random.fold_in(key, step_idx)
                obs_i, next_st_i, rew_i, done_i, info_i = self._env.step(
                    step_key, inner_st, chosen_action, environment_config
                )
                return (
                    step_idx + jnp.int32(1),
                    jnp.asarray(obs_i, dtype=obs_spec.dtype),
                    next_st_i,
                    jnp.asarray(rew_i, dtype=rew_spec.dtype),
                    jnp.asarray(prev_done | done_i, dtype=done_spec.dtype),
                    info_i,
                )

            _, final_obs, final_st, final_rew, final_done, final_info = jax.lax.while_loop(_cond, _body, init_carry)
            return final_obs, final_st, final_rew, final_done, final_info

        def _no_step(_):
            return (
                jnp.asarray(env_state.last_observation, dtype=obs_spec.dtype),
                env_state.environment_state,
                jnp.zeros(rew_spec.shape, dtype=rew_spec.dtype),
                jnp.zeros(done_spec.shape, dtype=done_spec.dtype),
                zero_info,
            )

        observation, next_inner_state, reward, done, info = jax.lax.cond(obs_ready, _do_steps, _no_step, None)
        next_env_state = AsyncEnvironmentState(
            time=new_time,
            environment_state=next_inner_state,
            last_observation=observation,
        )
        return (
            observation,
            next_env_state,
            reward,
            done,
            {**info, "obs_ready": obs_ready, "env_steps_elapsed": env_steps},
        )
