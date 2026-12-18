"""Pure-JAX asynchronous interface for Gymnax environments."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from gymnax.wrappers.purerl import GymnaxWrapper

from async_rl.helpers.missed_interaction import replace_missed_interaction


class AsyncInterfaceState(NamedTuple):
    """State carried across steps of AsyncInterface and its wrapped Gymnax environment."""

    # WallClock time in sim using ticks.
    time: jax.Array

    # Tick when the agent last stepped.
    tick_of_last_agent_step: jax.Array

    # Last action received by the agent, used during catchup.
    last_action_received_from_agent: jax.Array

    # State of Wrapped Gymnax environment.
    environment_state: Any

    def __enter__(self) -> AsyncInterfaceState:
        """Return this interface state on entry to a tick context block."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        """Exit a tick context block without suppressing exceptions."""
        return False


class AsyncInterface(GymnaxWrapper):
    """Wrap a Gymnax environment with deterministic asynchronous timing."""

    def __init__(
        self,
        env: Any,
        agent_processing_delay_in_ticks: int | jax.Array = 0,
        environment_step_per_ticks: int | jax.Array = 1,
        agent_discount_factor: float | jax.Array = 0.999,
        on_missed_interaction: Any = replace_missed_interaction,
    ):
        """Initialize the asynchronous interface around a Gymnax environment.

        Args:
            env: Gymnax environment to wrap.
            agent_processing_delay_in_ticks: Default agent processing delay applied when a caller uses only step.
            environment_step_per_ticks: Ticks elapsed for one step of the wrapped environment.
            agent_discount_factor: Discount factor used when accumulating rewards from missed environment steps.
            on_missed_interaction: Optional hook for reconciling missed environment steps.
                Defaults to replace_missed_interaction.
        """
        super().__init__(env)
        self.agent_processing_delay_in_ticks = agent_processing_delay_in_ticks
        self.environment_step_per_ticks = environment_step_per_ticks
        self.agent_discount_factor = agent_discount_factor
        self._on_missed_interaction = on_missed_interaction

    def reset(
        self,
        key: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncInterfaceState]:
        """Reset the wrapped environment and initialize the asynchronous interface state.

        Note: setting the default action is deferred to the first step.

        Args:
            key: JAX PRNG key.
            environment_config: Optional configuration forwarded to the wrapped Gymnax environment (None uses env defaults).

        Returns:
            Tuple of the initial observation and AsyncInterfaceState.
        """
        # First, reset the environment
        observation, environment_state = self._env.reset(key, environment_config)

        # Then, we populate buffers using the environment and set a dummy last action until we see the first step.
        action_space = self._env.action_space(environment_config)
        interface_state = AsyncInterfaceState(
            time=jnp.int32(0),
            tick_of_last_agent_step=jnp.int32(0),
            last_action_received_from_agent=jnp.zeros(action_space.shape, dtype=action_space.dtype),
            environment_state=environment_state,
        )

        return observation, interface_state

    def step(
        self,
        key: jax.Array,
        interface_state: AsyncInterfaceState,
        action: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncInterfaceState, jax.Array, jax.Array, dict[str, Any]]:
        """Execute the asynchronous step.

        Advances the wrapped environment. If the agent is delayed then the last action is used.
        If communication delays should be modelled explicitly, see DelayedCommAsyncInterface.

        Args:
            key: JAX PRNG key.
            interface_state: Current AsyncInterfaceState.
            action: Action sent by the agent.
            environment_config: Optional configuration forwarded to the wrapped Gymnax environment (None uses env defaults).

        Returns:
            Standard Gymnax five-tuple of observation, next AsyncInterfaceState,
            reward, done flag, and info dictionary.
        """
        # Add agent step delay
        interface_state = self.tick(interface_state, "agent_step")

        elapsed_env_steps = interface_state.tick_of_last_agent_step // self.environment_step_per_ticks
        catchup_env_steps = interface_state.time // self.environment_step_per_ticks - elapsed_env_steps
        action_for_env_steps = jnp.where(catchup_env_steps > 0, interface_state.last_action_received_from_agent, action)

        # Loop over steps using either the old action to catchup or the new action
        # rewards are accumulated independantly of the 
        def _step_env(env_steps, environment_state):
            observation, environment_state, reward, done, info = self._env.step(
                jax.random.fold_in(key, env_steps), environment_state, action_for_env_steps, environment_config
            )
            return environment_state, (observation, reward, done, info), reward

        def _has_missed_step(carry):
            _, (_, _, done, _), _, env_steps = carry
            return (env_steps < catchup_env_steps) & (~done)

        def _step_missed(carry):
            environment_state, transition, undiscounted_reward, env_steps = carry
            environment_state, next_transition, next_reward = _step_env(env_steps, environment_state)
            transition = self._on_missed_interaction(transition, next_transition, env_steps, self.agent_discount_factor)
            return environment_state, transition, undiscounted_reward + next_reward, env_steps + 1

        environment_state, (observation, reward, done, info), undiscounted_reward, env_steps = jax.lax.while_loop(
            _has_missed_step, _step_missed, (*_step_env(0, interface_state.environment_state), jnp.int32(1))
        )

        # Update interface state and return the Gymnax five-tuple.
        tick_after_actual_step = jnp.maximum(
            interface_state.time, (elapsed_env_steps + 1) * self.environment_step_per_ticks
        )
        next_interface_state = interface_state._replace(
            time=tick_after_actual_step,
            tick_of_last_agent_step=tick_after_actual_step,
            last_action_received_from_agent=action,
            environment_state=environment_state,
        )
        info = {
            **info,
            "env_steps_elapsed": env_steps,
            "undiscounted_reward": undiscounted_reward, # needed to evaluate transitions that are missed
            "wait_ticks": tick_after_actual_step - interface_state.time,
        }
        return observation, next_interface_state, reward, done, info

    def tick(
        self,
        interface_state: AsyncInterfaceState,
        label: str,
        dt: int | jax.Array | None = None,
    ) -> AsyncInterfaceState:
        """Record elapsed integer ticks for a labeled stage on the interface state.

        Supports direct calls and context blocks (`with interface.tick(...) as interface_state:`).

        Args:
            interface_state: Current AsyncInterfaceState.
            label: Name of the stage (for example, agent_step).
            dt: Optional integer tick count. When omitted, uses agent_processing_delay_in_ticks for agent_step or zero.

        Returns:
            Updated AsyncInterfaceState.
        """
        default_ticks = self.agent_processing_delay_in_ticks if label == "agent_step" else 0
        ticks = default_ticks if dt is None else dt
        ticks = jnp.where(interface_state.tick_of_last_agent_step == 0, 0, ticks)
        return interface_state._replace(time=interface_state.time + ticks)
