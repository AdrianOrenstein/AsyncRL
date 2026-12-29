from __future__ import annotations

from typing import Any

import jax
from flax import struct
from interfaces.async_interface import AgentAsyncInterface


@struct.dataclass
class MultiThreadedPerceiveAndUpdate(AgentAsyncInterface):
    """Multi-threaded schedule: steps perceive/act and updates on the same tick."""

    def schedule(
        self,
        observation: Any,
        obs_ready: jax.Array,
    ) -> MultiThreadedPerceiveAndUpdate:
        """Step inference on the policy path and the update countdown on the learner path during the same tick."""
        agent = self._step_inference(observation, obs_ready)
        return agent._step_update()


__all__ = ["MultiThreadedPerceiveAndUpdate"]
