"""Asynchronous agent interface separating execution from scheduling."""

from __future__ import annotations

from typing import Any

import jax
from algs.agent import Agent
from flax import struct


@struct.dataclass
class AsyncAgent(Agent):
    """Asynchronous agent base class adding schedule on top of Agent.step."""

    def schedule(
        self,
        observation: Any,
        rng: jax.Array,
    ) -> tuple[AsyncAgent, Any, dict[str, Any], jax.Array]:
        """Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."""
        return self.step(observation, rng)
