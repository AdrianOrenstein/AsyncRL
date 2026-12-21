"""Single-threaded non-blocking execution scenarios (paused/resumed and discarded/rescheduled)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from sim.sim import EnvObservation, SimAgent, clear_all_tick_flags


@struct.dataclass
class SingleThreadedNonBlockingAgent(SimAgent):
    """Single-threaded non-blocking scenario: pauses background_plan whenever inference steps."""

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress()

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreadedNonBlockingAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Prioritize inference on fresh observations, pausing the update timer until inference finishes."""
        # Reset per-tick timeline flags and fold/commit any completed transition on obs_ready.
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        # Give inference priority on the single thread so skipping the update timer pauses it.
        inference_cost = agent._inference_ticks_total()
        inference_uses_tick = agent._inference_blocked() | (jnp.bool_(observation.obs_ready) & (inference_cost > 0))

        def _when_inference_free(carry: tuple[SingleThreadedNonBlockingAgent, jax.Array]):
            current, key = carry
            # When inference costs 0 ticks, pick the new action without stealing an update tick.
            current, key = jax.lax.cond(
                jnp.bool_(observation.obs_ready) & (inference_cost == 0),
                lambda inner: inner[0]._step_inference(observation, inner[1]),
                lambda inner: inner,
                (current, key),
            )
            current = jax.lax.cond(
                current._update_timer.ticks_left > 0,
                lambda target: target._step_background_plan(),
                lambda target: target,
                current,
            )
            return current, key

        agent, rng = jax.lax.cond(
            inference_uses_tick,
            lambda carry: carry[0]._step_inference(observation, carry[1]),
            _when_inference_free,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedRescheduledAgent(SingleThreadedNonBlockingAgent):
    """Single-threaded non-blocking scenario: cancels partial background_plan and reschedules after inference."""

    # Number of times the current update has been cancelled before completing.
    discard_count: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

    # True while a cancelled update waits for perceive and act to finish before rescheduling.
    reschedule_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    # Saved background_plan value so the rescheduled update installs the same computed result.
    deferred_update: Any = struct.field(kw_only=True, default=None)

    # Maximum cancels per update before completing the rescheduled update without further preemption.
    max_discards: int = struct.field(pytree_node=False, kw_only=True, default=1)

    def _prioritizing_rescheduled_update(self) -> jax.Array:
        inference_running = self._inference_in_progress()
        has_update = (self._update_timer.ticks_left > 0) | self.reschedule_pending
        return has_update & (self.discard_count >= jnp.int32(self.max_discards)) & (~inference_running)

    def _inference_blocked(self) -> jax.Array:
        return super()._inference_blocked() | self._prioritizing_rescheduled_update()

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreadedRescheduledAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Cancel partial updates on obs_ready up to max_discards, then reschedule to completion."""
        # Reset per-tick timeline flags and fold/commit any completed transition on obs_ready.
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        # Once max_discards is reached and inference is free, start/finish the rescheduled update without preemption.
        def _finish_rescheduled(carry: tuple[SingleThreadedRescheduledAgent, jax.Array]):
            current, key = carry
            current = jax.lax.cond(
                current.reschedule_pending,
                lambda target: target._start_update_timer(target.deferred_update).replace(
                    reschedule_pending=jnp.bool_(False)
                ),
                lambda target: target,
                current,
            )
            current = current._step_background_plan()
            finished = current._update_timer.ticks_left == 0
            current = current.replace(discard_count=jnp.where(finished, jnp.int32(0), current.discard_count))
            return current, key

        # Otherwise cancel any partial update when obs_ready arrives, then step non-blocking inference.
        def _cancel_or_non_blocking(carry: tuple[SingleThreadedRescheduledAgent, jax.Array]):
            current, key = carry
            in_progress = (current._update_timer.ticks_left > 0) & (
                current._update_timer.ticks_left < current._update_timer.default_ticks
            )
            will_cancel = jnp.bool_(observation.obs_ready) & in_progress

            def _do_cancel(target: SingleThreadedRescheduledAgent) -> SingleThreadedRescheduledAgent:
                saved_update = target._update_timer.pending
                return target._cancel_update_timer().replace(
                    discard_count=target.discard_count + jnp.int32(1),
                    reschedule_pending=jnp.bool_(True),
                    deferred_update=saved_update,
                )

            current = jax.lax.cond(will_cancel, _do_cancel, lambda unchanged: unchanged, current)

            inference_cost = current._inference_ticks_total()
            inference_uses_tick = current._inference_in_progress() | (
                jnp.bool_(observation.obs_ready) & (inference_cost > 0)
            )

            def _when_free(inner: tuple[SingleThreadedRescheduledAgent, jax.Array]):
                target, inner_key = inner
                target = jax.lax.cond(
                    target.reschedule_pending,
                    lambda item: item._start_update_timer(item.deferred_update).replace(
                        reschedule_pending=jnp.bool_(False)
                    ),
                    lambda item: item,
                    target,
                )
                target = jax.lax.cond(
                    target._update_timer.ticks_left > 0,
                    lambda item: item._step_background_plan(),
                    lambda item: item,
                    target,
                )
                return target, inner_key

            return jax.lax.cond(
                inference_uses_tick,
                lambda inner: inner[0]._step_inference(observation, inner[1]),
                _when_free,
                (current, key),
            )

        agent, rng = jax.lax.cond(
            agent._prioritizing_rescheduled_update(),
            _finish_rescheduled,
            _cancel_or_non_blocking,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedNonBlockingDropAgent(SingleThreadedNonBlockingAgent):
    """Single-threaded non-blocking scenario: starts update like blocking and cancels it on the next obs_ready."""

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreadedNonBlockingDropAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Start background_plan immediately on rollout completion, then cancel it if a new observation arrives."""
        # Reset per-tick timeline flags and fold/commit any completed transition on obs_ready.
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        # If an update just started on this tick, begin stepping it immediately as in single-threaded blocking.
        just_started_update = (agent._update_timer.ticks_left == agent._update_timer.default_ticks) & (
            agent._update_timer.default_ticks > 0
        )
        in_progress_update = (agent._update_timer.ticks_left > 0) & (~just_started_update)
        interrupted_by_obs = jnp.bool_(observation.obs_ready) & in_progress_update

        # Cancel an in-progress update when a fresh observation arrives (producing a discarded update).
        agent = jax.lax.cond(
            interrupted_by_obs,
            lambda target: target._cancel_update_timer(),
            lambda unchanged: unchanged,
            agent,
        )

        # Step the update timer if it is still counting down, otherwise step inference.
        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            lambda carry: (carry[0]._step_background_plan(), carry[1]),
            lambda carry: carry[0]._step_inference(observation, carry[1]),
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


__all__ = [
    "SingleThreadedNonBlockingAgent",
    "SingleThreadedNonBlockingDropAgent",
    "SingleThreadedRescheduledAgent",
]
