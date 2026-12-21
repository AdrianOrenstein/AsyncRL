"""Single-threaded blocking execution scenario for any SimAgent algorithm."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from sim.sim import EnvObservation, SimAgent, clear_all_tick_flags


@struct.dataclass
class SingleThreadedAgent(SimAgent):
    """Single-threaded blocking scenario: perceives and acts first, then blocks on updates while folding missed steps."""

    # True when a newly committed update waits for the current perceive/act cycle to finish before blocking.
    update_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress() | (self._update_timer.ticks_left > 0)

    def _promote_decision(self) -> SingleThreadedAgent:
        promoted = super()._promote_decision()

        def _arm_update(target: SingleThreadedAgent) -> SingleThreadedAgent:
            armed = target._update_timer.replace(ticks_left=target._update_timer.default_ticks)
            return target.replace(
                timers={**target.timers, target._update_timer_name: armed},
                update_pending=jnp.bool_(False),
            )

        return jax.lax.cond(promoted.update_pending, _arm_update, lambda unchanged: unchanged, promoted)

    def _defer_just_started_update(self, was_updating: jax.Array) -> SingleThreadedAgent:
        """Pause a newly started blocking update until perceive and act finish sending the next action."""
        started_update = (~was_updating) & (self._update_timer.ticks_left > 0)

        def _pause(target: SingleThreadedAgent) -> SingleThreadedAgent:
            paused = target._update_timer.replace(ticks_left=jnp.int32(0))
            return target.replace(
                timers={**target.timers, target._update_timer_name: paused},
                update_pending=jnp.bool_(True),
            )

        return jax.lax.cond(started_update, _pause, lambda unchanged: unchanged, self)

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreadedAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Advance one tick: step blocking updates exclusively, or step inference before arming any pending update."""
        was_updating = self._update_timer.ticks_left > 0
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)
        agent = agent._defer_just_started_update(was_updating)

        def _when_blocking(carry: tuple[SingleThreadedAgent, jax.Array]):
            current, key = carry
            return current._step_background_plan(), key

        def _when_not_updating(carry: tuple[SingleThreadedAgent, jax.Array]):
            current, key = carry
            return current._step_inference(observation, key)

        # If the update timer is counting down, step only the update timer and block inference.
        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            _when_blocking,
            _when_not_updating,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedStaleObsAgent(SingleThreadedAgent):
    """Single-threaded blocking scenario that perceives the most recent observation once idle after an update."""

    # True when an observation arrived while blocked and has not yet been perceived.
    has_unseen_obs: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreadedStaleObsAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Block during updates, then use the most recent observation to perceive and act when idle."""
        # Reset per-tick timeline flags and fold/commit any completed transition on obs_ready.
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        # Record if a new observation arrived while blocked on an update or inference.
        missed_obs = jnp.bool_(observation.obs_ready) & agent._inference_blocked()
        has_unseen = agent.has_unseen_obs | missed_obs

        def _when_blocking(carry: tuple[SingleThreadedStaleObsAgent, jax.Array]):
            current, key = carry
            return current._step_background_plan().replace(has_unseen_obs=has_unseen), key

        def _when_not_updating(carry: tuple[SingleThreadedStaleObsAgent, jax.Array]):
            current, key = carry
            idle = ~current._inference_in_progress()
            trigger_obs_ready = jnp.bool_(observation.obs_ready) | (idle & has_unseen)
            effective_obs = observation._replace(obs_ready=trigger_obs_ready)
            next_unseen = jnp.where(idle & trigger_obs_ready, jnp.bool_(False), has_unseen)
            updated, key = current._step_inference(effective_obs, key)
            return updated.replace(has_unseen_obs=next_unseen), key

        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            _when_blocking,
            _when_not_updating,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


__all__ = ["SingleThreadedAgent", "SingleThreadedStaleObsAgent"]
