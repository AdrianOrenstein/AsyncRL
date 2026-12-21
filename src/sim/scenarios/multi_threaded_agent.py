"""Multi-threaded execution scenario for any SimAgent algorithm."""

from __future__ import annotations

from typing import Any

import jax
from flax import struct

from sim.sim import EnvObservation, SimAgent, clear_all_tick_flags


@struct.dataclass
class MultiThreadedAgent(SimAgent):
    """Multi-threaded scenario: steps perceive/act and background_plan on the same tick."""

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress()

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[MultiThreadedAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Step inference on the policy path and the update timer on the learner path during the same tick."""
        # Reset per-tick timeline flags and fold/commit any completed transition on obs_ready.
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        # Step inference and the update timer on the same tick so their active ticks overlap on the timeline.
        agent, rng = agent._step_inference(observation, rng)
        agent = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            lambda target: target._step_background_plan(),
            lambda target: target,
            agent,
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


__all__ = ["MultiThreadedAgent"]
