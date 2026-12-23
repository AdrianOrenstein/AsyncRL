from __future__ import annotations

from typing import Any

import jax
from flax import struct
from interfaces import AgentAsyncInterface


@struct.dataclass
class MultiThreadedPerceiveAndUpdate(AgentAsyncInterface):
    """Multi-threaded schedule: steps perceive/act and updates on the same tick."""

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[MultiThreadedPerceiveAndUpdate, jax.Array]:
        """Step inference on the policy path and the update countdown on the learner path during the same tick."""
        agent, rng = self._step_inference(observation, new_observation, rng)
        return agent._step_update(), rng


__all__ = ["MultiThreadedPerceiveAndUpdate"]
