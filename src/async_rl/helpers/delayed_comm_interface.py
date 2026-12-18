"""Optional AsyncInterface subclass adding communication link delays."""

from __future__ import annotations

from typing import Any

import jax

from async_rl.async_interface import AsyncInterface, AsyncInterfaceState
from async_rl.helpers.missed_interaction import replace_missed_interaction


class DelayedCommAsyncInterface(AsyncInterface):
    """AsyncInterface extension adding action and observation communication delays."""

    def __init__(
        self,
        env: Any,
        agent_processing_delay_in_ticks: int | jax.Array = 0,
        environment_step_per_ticks: int | jax.Array = 1,
        agent_discount_factor: float | jax.Array = 0.999,
        communication_delay_to_env_in_ticks: int | jax.Array = 0,
        communication_delay_to_agent_in_ticks: int | jax.Array = 0,
        on_missed_interaction: Any = replace_missed_interaction,
    ):
        """Initialize the delayed communication interface around a Gymnax environment."""
        super().__init__(
            env,
            agent_processing_delay_in_ticks=agent_processing_delay_in_ticks,
            environment_step_per_ticks=environment_step_per_ticks,
            agent_discount_factor=agent_discount_factor,
            on_missed_interaction=on_missed_interaction,
        )
        self.communication_delay_to_env_in_ticks = communication_delay_to_env_in_ticks
        self.communication_delay_to_agent_in_ticks = communication_delay_to_agent_in_ticks

    def step(
        self,
        key: jax.Array,
        interface_state: AsyncInterfaceState,
        action: jax.Array,
        environment_config: Any = None,
    ) -> tuple[jax.Array, AsyncInterfaceState, jax.Array, jax.Array, dict[str, Any]]:
        """Execute a step with action and observation communication delays."""
        interface_state = self.tick(interface_state, "comm_to_env", self.communication_delay_to_env_in_ticks)
        observation, interface_state, reward, done, info = super().step(
            key, interface_state, action, environment_config
        )
        interface_state = self.tick(interface_state, "comm_to_agent", self.communication_delay_to_agent_in_ticks)
        return observation, interface_state, reward, done, info
